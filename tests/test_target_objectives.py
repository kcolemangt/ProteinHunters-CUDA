"""A strong first target must not conceal a failing second target."""

import copy

import numpy as np
import pytest

from proteinhunters.constraints import Requirements
from proteinhunters.job_spec import build
from proteinhunters.objectives import TargetPlan, reduce_losses, score_contexts


@pytest.mark.parametrize("mode,count", [("dual", 2), ("bispecific", 3)])
def test_target_contexts_preserve_the_binder_and_partition_every_antigen(mode, count):
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])
    original = copy.deepcopy(job)
    plan = TargetPlan.build(job, mode)
    contexts = plan.contexts(job)
    assert len(contexts) == count
    assert contexts[-1][1]["sequences"][1]["protein"]["id"] == "C"
    assert all(
        context["sequences"][0] == job["sequences"][0] for _, context in contexts
    )
    assert job == original


@pytest.mark.parametrize("groups", ["B", "B,B", "B,D", "B+C", "B,,C"])
def test_target_groups_cannot_omit_duplicate_or_invent_antigens(groups):
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])
    with pytest.raises(ValueError, match=r"at least two|cover every"):
        TargetPlan.build(job, "dual", groups)


def test_maximum_loss_uses_the_weaker_targets_gradient_and_handles_ties():
    a, b = np.ones((3, 20)), np.full((3, 20), 4.0)
    loss, gradient = reduce_losses([(1.0, a), (3.0, b)])
    assert loss == 3
    np.testing.assert_array_equal(gradient, b)
    _, gradient = reduce_losses([(3.0, a), (3.0, b)])
    np.testing.assert_array_equal(gradient, 2.5)


@pytest.mark.parametrize("mode", ["dual", "bispecific"])
def test_candidate_scores_and_acceptance_use_all_independent_contexts(
    tmp_path, mode, monkeypatch
):
    monkeypatch.setattr(
        "proteinhunters.objectives.chain_contact_distance", lambda *args: 3.0
    )
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])
    seen = []

    def fold(worker, context, sequence, output, **kwargs):
        ids = tuple(entity["protein"]["id"] for entity in context["sequences"][1:])
        seen.append(ids)
        score = 0.2 if ids == ("C",) else 0.95
        return {
            "cif": str(output / "holo.cif"),
            "iptm": score,
            "plddt": 0.9,
            "ipsae": 0.7,
            "seconds": 0.1,
            "seq": sequence,
            "per_target_confidence": {chain: {"iptm": score} for chain in ids},
        }

    result = score_contexts(
        fold,
        None,
        job,
        "AAA",
        tmp_path / "run",
        plan=TargetPlan.build(job, mode),
        requirements=Requirements(),
    )
    assert result["iptm"] == 0.2 and result["objective_score"] == 0.2
    assert ("B",) in seen and ("C",) in seen
    if mode == "bispecific":
        assert ("B", "C") in seen
        assert "/joint/" in result["cif"]


def test_a_removed_bond_endpoint_is_refused():
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])
    job["bondedAtomPairs"] = [[["B", 1, "N"], ["C", 1, "C"]]]
    with pytest.raises(ValueError, match="endpoint"):
        TargetPlan.build(job, "dual").contexts(job)


@pytest.mark.parametrize(
    "distance,weak_joint,expected_score,passed",
    [
        (3.0, 0.1, 0.1, True),
        (30.0, 0.95, 0.95, False),
    ],
)
def test_bispecific_joint_interfaces_cannot_hide_weak_or_disconnected_antigen(
    tmp_path, monkeypatch, distance, weak_joint, expected_score, passed
):
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])
    monkeypatch.setattr(
        "proteinhunters.objectives.chain_contact_distance",
        lambda path, group: (
            distance if "joint" in str(path) and group == ("C",) else 3.0
        ),
    )

    def fold(worker, context, sequence, output, **kwargs):
        return {
            "cif": str(output / "holo.cif"),
            "iptm": 0.95,
            "plddt": 0.9,
            "ipsae": 0.7,
            "seconds": 0.1,
            "per_target_confidence": {"B": {"iptm": 0.95}, "C": {"iptm": weak_joint}},
        }

    result = score_contexts(
        fold,
        None,
        job,
        "AAA",
        tmp_path / "run",
        plan=TargetPlan.build(job, "bispecific"),
        requirements=Requirements(),
    )
    assert result["iptm"] == expected_score
    assert result["requirements_passed"] is passed
    if not passed:
        assert result["objective_score"] < result["iptm"]


@pytest.mark.parametrize("ef2,offset", [(False, 1), (True, 0)])
def test_joint_gradient_contains_one_interface_group_per_antigen(ef2, offset):
    job = build(binder_sequence="AAA", targets=["ACDE", "FGHI"])

    class Features:
        def metadata(self, name):
            return 11

        def tensor(self, *args):
            return np.array([offset] * 3 + [offset + 1] * 4 + [offset + 2] * 4)

    plan = TargetPlan.build(job, "bispecific", interface_distance=7.5)
    groups = plan.distance_groups(job, Features(), ef2=ef2)
    assert len(groups) == 2
    assert groups[0]["pairs"] == [(i, j) for i in range(3) for j in range(3, 7)]
    assert groups[1]["pairs"] == [(i, j) for i in range(3) for j in range(7, 11)]
    assert all(group["upper"] == 7.5 and group["weight"] == 0.5 for group in groups)
    assert TargetPlan.from_snapshot(plan.snapshot(), job) == plan
