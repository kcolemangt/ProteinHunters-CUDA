import math

import numpy as np
import pytest

from proteinhunters.design_scores import (
    IPAE_NORMALIZER,
    pae_scores,
    plddt_scores,
    sequence_scores,
    structure_scores,
    success_criteria,
)


def test_interface_pae_uses_both_off_diagonal_blocks():
    """PAE is not symmetric, so a mean over one block is a different number."""
    pae = np.array(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [8.0, 8.0, 1.0, 1.0],
            [8.0, 8.0, 1.0, 1.0],
        ]
    )
    out = pae_scores(pae, list("AABB"), "A")

    assert out["i_pae_mean"] == pytest.approx(5.0)
    assert out["i_pae_min"] == pytest.approx(2.0)
    assert out["pae_interaction"] == out["i_pae_mean"]


def test_normalized_ipae_is_the_bindcraft2_scale():
    """BindCraft2's 0.35 is about 10.85 A: the two thresholds must agree."""
    pae = np.full((4, 4), 10.85)
    out = pae_scores(pae, list("AABB"), "A")
    assert out["i_pae_norm"] == pytest.approx(10.85 / IPAE_NORMALIZER, rel=1e-6)
    assert out["i_pae_norm"] == pytest.approx(0.35, abs=0.002)


def test_a_single_chain_has_no_interface():
    out = pae_scores(np.ones((4, 4)), list("AAAA"), "A")
    assert math.isnan(out["i_pae_mean"])
    assert not math.isnan(out["pae_mean"])


def test_plddt_splits_binder_from_target():
    out = plddt_scores([90.0, 92.0, 70.0, 72.0], list("AABB"), "A")
    assert out["binder_plddt"] == pytest.approx(91.0)
    assert out["target_plddt"] == pytest.approx(71.0)
    assert out["plddt"] == pytest.approx(81.0)


def test_sequence_scores_charge_and_composition():
    out = sequence_scores("KKRRDDEE")
    assert out["binder_net_charge"] == 0
    assert out["binder_cysteines"] == 0
    assert sequence_scores("AAAC")["binder_hydrophobic_fraction"] == pytest.approx(1.0)


def test_missing_measurements_give_no_verdict_not_a_failure():
    "Validate and process the requested operation."
    out = success_criteria({"iptm": 0.9})
    assert out["success_iptm80"] is True
    assert out["success_rfdiffusion"] is None
    assert out["success_alphaproteo"] is None
    assert out["success_bindcraft2"] is None


def test_each_paper_is_scored_on_its_own_thresholds():
    metrics = {
        "pae_interaction": 8.25,
        "i_pae_mean": 8.25,
        "i_pae_norm": 8.25 / IPAE_NORMALIZER,
        "binder_plddt": 88.0,
        "plddt": 91.0,
        "apo_rmsd": 0.8,
        "apo_plddt": 85.0,
        "iptm": 0.82,
        "ptm": 0.70,
        "backbone_clashes": 0,
        "interface_residues": 12,
    }
    out = success_criteria(metrics)
    assert out["success_rfdiffusion"] is True
    assert out["success_alphaproteo"] is False
    assert out["success_bindcraft2"] is True
    assert out["success_iptm80"] is True


def test_plddt_thresholds_accept_either_scale():
    """native pLDDT is 0-100, BindCraft2 states its filters on 0-1."""
    base = {
        "pae_interaction": 5.0,
        "i_pae_mean": 5.0,
        "i_pae_norm": 5.0 / IPAE_NORMALIZER,
        "apo_rmsd": 0.5,
        "iptm": 0.9,
        "ptm": 0.8,
        "backbone_clashes": 0,
        "interface_residues": 10,
    }
    hundred = success_criteria(
        {**base, "binder_plddt": 95.0, "plddt": 95.0, "apo_plddt": 95.0}
    )
    unit = success_criteria(
        {**base, "binder_plddt": 0.95, "plddt": 0.95, "apo_plddt": 0.95}
    )
    assert hundred["success_bindcraft2"] is unit["success_bindcraft2"] is True
    assert hundred["success_alphaproteo"] is unit["success_alphaproteo"] is True


def _pdb(n_binder, n_target, gap=3.8, separation=12.0):
    lines = []
    i = 0
    for k in range(n_binder):
        i += 1
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{k + 1:4d}    "
            f"{k * gap:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00"
        )
    for k in range(n_target):
        i += 1
        lines.append(
            f"ATOM  {i:5d}  CA  ALA B{k + 1:4d}    "
            f"{k * gap:8.3f}{separation:8.3f}{0.0:8.3f}  1.00  0.00"
        )
    return "\n".join(lines) + "\nEND\n"


def test_structure_scores_counts_interface_clashes_and_breaks(tmp_path):
    far = tmp_path / "far.pdb"
    far.write_text(_pdb(6, 6, separation=20.0))
    out = structure_scores(far, "A")
    assert out["binder_length"] == 6
    assert out["interface_residues"] == 0
    assert out["backbone_clashes"] == 0
    assert out["binder_chain_breaks"] == 0

    near = tmp_path / "near.pdb"
    near.write_text(_pdb(6, 6, separation=2.0))
    out = structure_scores(near, "A")
    assert out["interface_residues"] == 6
    assert out["backbone_clashes"] > 0


def test_a_backbone_gap_is_counted(tmp_path):
    broken = tmp_path / "b.pdb"
    broken.write_text(_pdb(5, 3, gap=9.0, separation=30.0))
    assert structure_scores(broken, "A")["binder_chain_breaks"] == 4


def test_the_new_scalars_survive_the_record_writer():
    """design_metric_record built its output from a fixed whitelist of six confidences,
    so everything design_scores computes was discarded before it reached metrics.json.
    Interface PAE is also in angstroms, so the maximum=1 gate the [0,1] confidences use
    would have rejected it as invalid."""
    from proteinhunters.metrics import design_metric_record

    metrics = {
        "binder_plddt": 90.0,
        "plddt": 85.0,
        "iptm": 0.82,
        "i_pae_mean": 8.25,
        "pae_interaction": 8.25,
        "i_pae_norm": 0.266,
        "pae_mean": 4.9,
        "target_plddt": 70.5,
        "interface_residues": 14,
        "backbone_clashes": 0,
        "binder_length": 120,
    }
    record = design_metric_record(metrics, plddt_scale=100)
    assert record["i_pae_mean"] == pytest.approx(8.25)
    assert record["pae_interaction"] == pytest.approx(8.25)
    assert record["i_pae_norm"] == pytest.approx(0.266)
    assert record["interface_residues"] == 14
    assert record["backbone_clashes"] == 0
    assert record["binder_length"] == 120
    assert record["iptm"] == pytest.approx(0.82)


def test_a_record_without_the_new_scalars_does_not_gain_null_keys():
    "Validate and process the requested operation."
    from proteinhunters.metrics import design_metric_record

    record = design_metric_record(
        {"binder_plddt": 90.0, "plddt": 85.0, "iptm": 0.82}, plddt_scale=100
    )
    for absent in ("i_pae_mean", "pae_interaction", "interface_residues"):
        assert absent not in record


def test_criteria_read_the_names_metrics_json_actually_uses():
    """The writer and the criteria use different vocabularies; the map is the bridge."""
    from proteinhunters.design_scores import METRIC_ALIASES, success_criteria

    assert METRIC_ALIASES == {
        "plddt": "complex_plddt",
        "apo_plddt": "apo_binder_plddt",
        "apo_rmsd": "binder_apo_holo_rmsd_angstrom",
    }
    as_written = {
        "iptm": 0.9,
        "ptm": 0.8,
        "binder_plddt": 90.0,
        "pae_interaction": 5.0,
        "i_pae_mean": 4.0,
        "i_pae_norm": 0.2,
        "backbone_clashes": 0,
        "interface_residues": 12,
        "complex_plddt": 0.95,
        "apo_binder_plddt": 0.9,
        "binder_apo_holo_rmsd_angstrom": 0.5,
    }
    verdicts = success_criteria(as_written)

    assert all(v is not None for v in verdicts.values()), verdicts
    assert verdicts["success_rfdiffusion"] is True
    assert verdicts["success_alphaproteo"] is True
    assert verdicts["success_bindcraft2"] is True


def test_the_canonical_name_still_wins_over_its_alias():
    from proteinhunters.design_scores import success_criteria

    both = {
        "iptm": 0.9,
        "ptm": 0.8,
        "binder_plddt": 90.0,
        "pae_interaction": 5.0,
        "i_pae_mean": 4.0,
        "i_pae_norm": 0.2,
        "backbone_clashes": 0,
        "interface_residues": 12,
        "apo_rmsd": 0.5,
        "binder_apo_holo_rmsd_angstrom": 99.0,
        "plddt": 0.95,
        "complex_plddt": 0.0,
        "apo_plddt": 0.9,
        "apo_binder_plddt": 0.0,
    }
    assert success_criteria(both)["success_rfdiffusion"] is True
    assert success_criteria(both)["success_alphaproteo"] is True


def test_a_genuinely_absent_measurement_is_still_None_not_False():
    "Validate and process the requested operation."
    from proteinhunters.design_scores import success_criteria

    partial = {"iptm": 0.9, "ptm": 0.8, "binder_plddt": 90.0, "pae_interaction": 5.0}
    verdicts = success_criteria(partial)
    assert verdicts["success_rfdiffusion"] is None
    assert verdicts["success_iptm80"] is True


def _two_target_pae():
    import numpy as np

    ids = np.array(["A"] * 4 + ["B"] * 3 + ["C"] * 3)
    pae = np.full((10, 10), 20.0)
    pae[0:4, 4:7] = 3.0
    pae[4:7, 0:4] = 3.0
    pae[0:4, 7:10] = 25.0
    pae[7:10, 0:4] = 25.0
    return pae, ids


def test_per_target_pae_separates_the_two_interfaces():
    """The pooled mean hides a failed second interface; this is what exposes it."""
    from proteinhunters.design_scores import pae_scores, per_target_pae

    pae, ids = _two_target_pae()
    per = per_target_pae(pae, ids)
    assert set(per) == {"B", "C"}
    assert per["B"]["i_pae_mean"] == 3.0
    assert per["C"]["i_pae_mean"] == 25.0
    pooled = pae_scores(pae, ids)["i_pae_mean"]

    assert per["B"]["i_pae_mean"] < pooled < per["C"]["i_pae_mean"]


def test_weakest_target_is_the_bispecific_bottleneck():
    from proteinhunters.design_scores import per_target_pae, weakest_target

    pae, ids = _two_target_pae()
    chain, worst = weakest_target(per_target_pae(pae, ids))
    assert chain == "C" and worst == 25.0


def test_per_target_pae_counts_each_target_chain():
    from proteinhunters.design_scores import per_target_pae

    pae, ids = _two_target_pae()
    per = per_target_pae(pae, ids)
    assert per["B"]["target_residues"] == 3 and per["C"]["target_residues"] == 3


def test_per_target_pae_is_empty_rather_than_optimistic_when_unusable():
    """An empty map must never be mistaken for perfect interfaces."""
    import numpy as np

    from proteinhunters.design_scores import per_target_pae, weakest_target

    assert per_target_pae(np.zeros(5), ["A"] * 5) == {}
    assert per_target_pae(np.zeros((4, 4)), ["A"] * 4) == {}
    chain, worst = weakest_target({})
    assert chain is None and math.isnan(worst)


def test_chain_pair_scores_splits_two_targets_from_the_summary():
    """The retrospective route: no NxN matrix needed, so old campaigns still split."""
    from proteinhunters.design_scores import chain_pair_scores

    summary = {
        "chain_ids": ["A"] * 3 + ["B"] * 2 + ["C"] * 2,
        "chain_pair_iptm": [[0.9, 0.85, 0.10], [0.85, 0.9, 0.05], [0.10, 0.05, 0.9]],
        "chain_pair_pae_min": [[0.7, 2.0, 24.0], [1.5, 0.7, 30.0], [22.0, 30.0, 0.7]],
    }
    per = chain_pair_scores(summary)
    assert set(per) == {"B", "C"}
    assert per["B"]["iptm"] == 0.85 and per["C"]["iptm"] == 0.10

    assert per["B"]["pae_min"] == 2.0
    assert per["C"]["pae_min"] == 24.0


def test_chain_pair_scores_reproduces_overall_iptm_for_one_target():
    from proteinhunters.design_scores import chain_pair_scores

    summary = {
        "chain_ids": ["A"] * 2 + ["B"] * 2,
        "chain_pair_iptm": [[0.9, 0.42], [0.42, 0.8]],
        "chain_pair_pae_min": [[0.7, 9.0], [8.0, 0.7]],
        "iptm": 0.42,
    }
    per = chain_pair_scores(summary)
    assert per["B"]["iptm"] == summary["iptm"]


def test_chain_pair_scores_is_empty_without_the_binder_chain():
    from proteinhunters.design_scores import chain_pair_scores

    assert chain_pair_scores({"chain_ids": ["B", "C"]}) == {}
    assert chain_pair_scores({}) == {}


def test_chain_pair_scores_survives_a_missing_matrix():
    """A summary with ids but no matrices must yield nothing, not a bogus zero."""
    from proteinhunters.design_scores import chain_pair_scores

    assert chain_pair_scores({"chain_ids": ["A", "B"]}) == {}
