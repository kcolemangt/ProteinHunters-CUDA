"""Verify that region scoring separates the framework, CDRs and target atoms."""

import copy
import json
from pathlib import Path

import gemmi
import numpy as np
import pytest

from tools.audit_vhh_controls import (
    add_alignment,
    assess,
    prediction_job,
    validate_regions,
)


def control():
    return {
        "sequence": "AGA",
        "annotation": {
            "regions": {
                "whole": [0, 1, 2],
                "domain": [0, 1, 2],
                "framework": [0, 2],
                "cdr": [1],
                "extensions": [],
            }
        },
    }


def prediction(tmp_path):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    confidence = {"atom_plddts": [], "atom_chain_ids": []}
    ca = [[0, 0, 0], [3.8, 0, 0], [3.8, 3.8, 0]]
    for chain_name in ("A", "B"):
        chain = gemmi.Chain(chain_name)
        specs = [
            ("ALA", [("N", 10), ("CA", 20), ("C", 10)]),
            ("GLY", [("CA", 40)]),
            ("ALA", [("CA", 80), ("CB", 100)]),
        ]
        if chain_name == "B":
            specs = [("GLY", [("CA", 99)])]
        for i, (resname, atoms) in enumerate(specs):
            residue = gemmi.Residue()
            residue.name, residue.seqid = resname, gemmi.SeqId(i + 1, " ")
            for name, value in atoms:
                atom = gemmi.Atom()
                atom.name = name
                atom.element = gemmi.Element(name[0])
                atom.pos = gemmi.Position(*ca[i])
                residue.add_atom(atom)
                confidence["atom_plddts"].append(value)
                confidence["atom_chain_ids"].append(chain_name)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    path = tmp_path / "model.cif"
    structure.make_mmcif_document().write_file(str(path))
    return {"structure": path, "confidence": confidence, "summary": {}}, np.asarray(ca)


def test_raw_atom_and_ca_means_exclude_target(tmp_path):
    result, _ = prediction(tmp_path)
    scores = assess(result, control())["regions"]
    assert scores["framework"]["mean_ca_plddt"] == 50
    assert scores["framework"]["mean_atom_plddt"] == 44
    assert scores["cdr"]["mean_ca_plddt"] == 40
    assert scores["whole"]["mean_ca_plddt"] == pytest.approx(140 / 3)


def test_reference_alignment_ignores_rigid_rotation_and_translation(tmp_path):
    result, ca = prediction(tmp_path)
    case = control()
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    case["reference"] = {"indices": [0, 1, 2], "ca": (ca @ rotation + 7).tolist()}
    rmsd = assess(result, case)["experimental_ca_rmsd"]
    assert rmsd["whole_ca_rmsd_angstrom"] < 1e-6
    assert "framework_ca_rmsd_angstrom" not in rmsd


@pytest.mark.parametrize("indices", [[-1, 1, 2], [0, 1, 3], [0, 0, 2]])
def test_invalid_reference_indices_rejected(tmp_path, indices):
    result, ca = prediction(tmp_path)
    case = control()
    case["reference"] = {"indices": indices, "ca": ca.tolist()}
    with pytest.raises(ValueError, match="experimental coordinate mapping"):
        assess(result, case)


def test_sequence_and_confidence_order_are_verified(tmp_path):
    result, _ = prediction(tmp_path)
    case = control()
    case["sequence"] = "AAA"
    with pytest.raises(ValueError, match="residue identities/order"):
        assess(result, case)
    result["confidence"]["atom_chain_ids"][0] = "B"
    with pytest.raises(ValueError, match="atom chains"):
        assess(result, control())


def test_framework_cdr_overlap_is_rejected():
    case = control()
    case["annotation"]["regions"]["framework"].append(1)
    with pytest.raises(ValueError, match="partition the domain"):
        validate_regions(case)


def test_assessment_references_never_become_prediction_templates():
    case = control()
    case["reference"] = {"pdb": "experimental", "ca": [[0, 0, 0]]}
    job = prediction_job(case)
    assert len(job["sequences"]) == 1
    assert job["sequences"][0]["protein"]["templates"] == []
    case["target"] = "GGG"
    assert len(prediction_job(case)["sequences"]) == 2


def test_msa_truncation_preserves_multiline_records_and_query(tmp_path):
    class Search:
        def fetch(self, sequence, output):
            return ">query\nAG\nA\n>hit\nA-aA\n>third\nAGA\n", {"rows": 3}

    case = control()
    add_alignment(case, Search(), tmp_path, 2)
    assert case["msa_provenance"]["rows_used"] == 2
    assert ">third" not in case["unpaired_msa"]
    protein = prediction_job(case)["sequences"][0]["protein"]
    assert protein["unpairedMsa"] == case["unpaired_msa"]
    wrong = copy.deepcopy(case)
    wrong["sequence"] = "AAA"
    with pytest.raises(ValueError, match="query does not match"):
        prediction_job(wrong)


def test_published_fixtures_have_consistent_regions_and_reference_mappings():
    path = Path(__file__).resolve().parents[1] / "examples/vhh-controls.json"
    fixtures = json.loads(path.read_text())
    assert len(fixtures["controls"]) == 13
    for case in fixtures["controls"]:
        validate_regions(case)
        if case.get("reference"):
            reference = case["reference"]
            assert len(reference["indices"]) == len(reference["ca"])
            assert set(reference["indices"]) <= set(range(len(case["sequence"])))
    parent = fixtures["controls"][0]
    assert len(parent["annotation"]["regions"]["framework"]) == 91
    assert len(parent["annotation"]["regions"]["extensions"]) == 9
