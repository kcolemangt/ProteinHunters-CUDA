import numpy as np
import pytest

from proteinhunters.metrics import interface_pae_scores, radius_of_gyration, rg_decision


def test_interface_scores_zero_pae_and_missing_partner():
    scores = interface_pae_scores(np.zeros((8, 8)), ["A"] * 4 + ["B"] * 4, "A")
    assert scores == {"ipsae": 1.0, "ipsae_max": 1.0, "ipsae_mean": 1.0}
    missing = interface_pae_scores(np.zeros((4, 4)), ["A"] * 4, "A")
    assert all(np.isnan(v) for v in missing.values())


def test_rg_preserves_reference_boundaries_and_rigid_invariance():
    xyz = np.array([[0, 0, 0], [2, 0, 0], [1, 1, 0.0]])
    moved = xyz[:, [1, 2, 0]] + 127
    assert radius_of_gyration(xyz) == pytest.approx(radius_of_gyration(moved))
    assert rg_decision(20)["passed"]
    assert not rg_decision(20.00001)["passed"]
    assert not rg_decision(18.5)["preferred"]
    assert rg_decision(18.49999)["preferred"]
    assert not rg_decision(float("nan"))["passed"]


def test_metric_record_retains_paths_and_missing_scores(tmp_path):
    from proteinhunters.metrics import design_metric_record

    path = tmp_path / "holo.cif"
    record = design_metric_record({"ptm": 0.7, "iptm": 0.6, "plddt": 0.8}, holo=path)
    assert record["holo_structure"] == str(path)
    assert record["iptm"] == 0.6
    assert record["ipsae"] is None


def test_native_confidence_preserves_threshold_and_rejects_atom_mismatch(tmp_path):
    import gemmi

    from proteinhunters.metrics import native_plddt, predicted_plddt

    pdb = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C  \nEND\n"
    structure = gemmi.read_pdb_string(pdb)
    path = tmp_path / "prediction.cif"
    structure.make_mmcif_document().write_file(str(path))
    full = {"atom_chain_ids": ["A"], "atom_plddts": [80.0001]}
    assert predicted_plddt(path)["binder_plddt"] == 0.8
    assert native_plddt(path, full)["binder_plddt"] > 0.8
    with pytest.raises(ValueError, match="atom chains"):
        native_plddt(path, dict(full, atom_chain_ids=["B"]))
    with pytest.raises(ValueError, match="Invalid native"):
        native_plddt(path, dict(full, atom_plddts=[float("nan")]))


def test_an_unmeasurable_radius_of_gyration_still_rejects_a_protein_binder():
    """For a protein it means the structure could not be read, which is a real fault."""
    from proteinhunters.metrics import rg_decision

    for absent in (None, float("nan"), "n/a"):
        assert not rg_decision(absent)["passed"]


def test_a_measured_radius_of_gyration_is_still_judged():
    from proteinhunters.metrics import rg_decision

    assert rg_decision(12.0)["passed"] and rg_decision(12.0)["preferred"]
    assert not rg_decision(25.0)["passed"]


def test_rg_can_be_left_out_of_the_choice_for_a_nucleic_binder():
    """A nucleic binder has no CA atoms; with require_rg off the metric decides alone."""
    from proteinhunters.metrics import choose_compact_candidate

    candidates = [
        {"iptm": 0.55, "binder_rg": float("nan")},
        {"iptm": 0.40, "binder_rg": float("nan")},
    ]
    assert (
        choose_compact_candidate(candidates, "iptm", 0.8, require_rg=False)["iptm"]
        == 0.55
    )

    assert choose_compact_candidate(candidates, "iptm", 0.8) is None


def _pdb(lines):
    return "\n".join(lines) + "\nEND\n"


def _chain(kind, n, spacing):
    """A straight chain of residues, one trace atom each, `spacing` A apart."""
    name, atom = ("DA", "C1'") if kind == "dna" else ("ALA", "CA")
    return [
        f"ATOM  {i + 1:5d}  {atom:<4}{name:>3} A{i + 1:4d}    "
        f"{i * spacing:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00"
        for i in range(n)
    ]


def test_binder_rg_traces_a_nucleic_binder_over_c1_prime(tmp_path):
    "Validate and process the requested operation."
    from proteinhunters.metrics import binder_rg

    path = tmp_path / "dna.pdb"
    path.write_text(_pdb(_chain("dna", 8, 3.4)))
    out = binder_rg(path, sequence="A" * 8)
    assert out["rg_angstrom"] > 0


def test_a_nucleic_binder_carries_no_compactness_verdict(tmp_path):
    """The thresholds are protein compactness; a duplex is an extended helix and would
    always read as failing. The radius is reported, the verdict withheld."""
    from proteinhunters.metrics import binder_rg

    path = tmp_path / "dna.pdb"
    path.write_text(_pdb(_chain("dna", 30, 3.4)))
    out = binder_rg(path)
    assert out["rg_angstrom"] > 20.0
    assert out["passed"] is None and out["preferred"] is None
    assert out["max_angstrom"] is None


def test_a_protein_binder_is_still_traced_over_ca_and_judged(tmp_path):
    from proteinhunters.metrics import binder_rg

    compact = tmp_path / "p.pdb"
    compact.write_text(_pdb(_chain("protein", 6, 3.8)))
    out = binder_rg(compact, sequence="A" * 6)
    assert out["passed"] is True and out["max_angstrom"] == 20.0
    extended = tmp_path / "q.pdb"
    extended.write_text(_pdb(_chain("protein", 60, 3.8)))
    assert binder_rg(extended)["passed"] is False
