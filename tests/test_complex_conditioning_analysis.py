"""Geometry and statistical units must remain valid in template comparisons."""

import copy

import gemmi
import pytest

from proteinhunters.job_spec import build
from tools.benchmark_complex_conditioning import conditioned_job, pose_agreement
from tools.report_complex_conditioning import experimental_pose_rmsd, paired_delta


def test_paired_validation_bootstrap_keeps_generation_arms_in_the_same_unit():
    baseline, alternative = {}, {}
    for seed in (7, 11, 53):
        for arm in ("msa", "target", "complex"):
            baseline["context", seed, arm] = {"iptm": 0.2}
            alternative["context", seed, arm] = {"iptm": 0.3}
    result = paired_delta(baseline, alternative, clustered=True)
    assert result["pairs"] == 9
    assert result["resampling_units"] == 3
    assert result["paired_sign_flip_p"] == pytest.approx(0.25)
    assert result["iptm_delta"] == pytest.approx(0.1)
    assert result["bootstrap_95_ci"] == pytest.approx([0.1, 0.1])


def test_conditioning_changes_only_the_requested_evidence():
    job = build(binder_sequence="ACDE", targets=["FGHI"])
    job["sequences"][1]["protein"]["unpairedMsa"] = ">target\nFGHI\n>homolog\nFGHV\n"
    case = {"job": job}
    before = copy.deepcopy(case)
    baseline = conditioned_job(case, "target_msa", "WWWW")
    target_template = conditioned_job(case, "target_template_single", "WWWW")
    complex_template = conditioned_job(case, "complex_template_single", "WWWW")
    assert baseline["sequences"][1:] == job["sequences"][1:]
    assert target_template == complex_template
    assert not target_template["sequences"][1]["protein"]["unpairedMsa"]
    assert baseline["sequences"][0]["protein"]["sequence"] == "WWWW"
    assert not baseline["sequences"][0]["protein"]["unpairedMsa"]
    assert case == before


def write_pose(path, *, transform=False, move_binder=False):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for name, points in [
        ("A", [(1, 1, 2), (2, 2, 3)]),
        ("B", [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4)]),
    ]:
        chain = gemmi.Chain(name)
        for i, (x, y, z) in enumerate(points):
            residue = gemmi.Residue()
            residue.name = "ALA"
            residue.seqid = gemmi.SeqId(i + 1, " ")
            atom = gemmi.Atom()
            atom.name = "CA"
            atom.element = gemmi.Element("C")
            if name == "A" and move_binder:
                x += 50
            if transform:
                x, y, z = -y + 12, x - 3, z + 17
            atom.pos = gemmi.Position(x, y, z)
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.make_mmcif_document().write_file(str(path))
    return path


def test_pose_agreement_removes_target_motion_but_retains_binder_displacement(tmp_path):
    reference = write_pose(tmp_path / "reference.cif")
    moved = write_pose(tmp_path / "moved.cif", transform=True)
    wrong = write_pose(tmp_path / "wrong.cif", transform=True, move_binder=True)
    assert pose_agreement(moved, reference) == pytest.approx(0, abs=1e-10)
    assert pose_agreement(wrong, reference) == pytest.approx(50, abs=1e-10)


def test_experimental_pose_mapping_handles_unresolved_target_residues(tmp_path):
    reference = {
        "binder_sequence": "AA",
        "target_sequence": "AAAA",
        "binder_indices": [0, 1],
        "binder_ca": [[1, 1, 2], [2, 2, 3]],
        "target_indices": [0, 2, 3],
        "target_ca": [[0, 0, 0], [0, 3, 0], [0, 0, 4]],
    }
    moved = write_pose(tmp_path / "moved.cif", transform=True)
    wrong = write_pose(tmp_path / "wrong.cif", transform=True, move_binder=True)
    assert experimental_pose_rmsd(moved, reference) == pytest.approx(0, abs=1e-10)
    assert experimental_pose_rmsd(wrong, reference) == pytest.approx(50, abs=1e-10)
    reference["binder_sequence"] = "WW"
    with pytest.raises(ValueError, match="unchanged parent sequence"):
        experimental_pose_rmsd(moved, reference)


def test_holm_correction_preserves_separate_class_families():
    from tools.report_complex_conditioning import adjust_comparisons

    first = {"paired_sign_flip_p": 0.01}
    second = {"paired_sign_flip_p": 0.04}
    antibody = {"paired_sign_flip_p": 0.03}
    rows = [
        {
            "category": "protein",
            "paired_against_target_msa": {"target": first, "complex": second},
        },
        {"category": "antibody", "paired_against_target_msa": {"complex": antibody}},
    ]
    adjust_comparisons(rows)
    assert first["holm_adjusted_p"] == pytest.approx(0.02)
    assert second["holm_adjusted_p"] == pytest.approx(0.04)
    assert antibody["holm_adjusted_p"] == pytest.approx(0.03)
    assert first["holm_family_comparisons"] == 2
    assert antibody["holm_family_comparisons"] == 1
