"""Backbone complex templates must retain pose and explicit residue indices."""

import copy

import gemmi
import pytest

from proteinhunters.job_spec import build
from proteinhunters.template_conditioning import prepare_structural_template


def specification():
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for name, offset in [("H", 0), ("T", 12)]:
        chain = gemmi.Chain(name)
        for i in range(4):
            residue = gemmi.Residue()
            residue.name = "ALA"
            residue.seqid = gemmi.SeqId(i + 1, " ")
            for j, key in enumerate(["N", "CA", "C", "O", "CB"]):
                atom = gemmi.Atom()
                atom.name = key
                atom.element = gemmi.Element(key[0])
                atom.pos = gemmi.Position(3 * i, j, offset)
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return {
        "mmcif": structure.make_mmcif_document().as_string(),
        "chain_map": {"A": "H", "B": "T"},
        "inter_chain": True,
    }


def test_complex_transport_preserves_coordinates_and_updates_query_labels(tmp_path):
    job = build(binder_sequence="WGYV", targets=["DEFG"])
    before = copy.deepcopy(job)
    args, info = prepare_structural_template(job, specification(), tmp_path)
    assert "+" in args[0] and "@0+" in args[0] and args[0].endswith("@1")
    assert info["coverage"] == {"A": 4, "B": 4}
    assert info["inter_chain_geometry"]
    assert job == before
    for i, (sequence, offset) in enumerate([("WGYV", 0), ("DEFG", 12)]):
        structure = gemmi.read_structure(str(tmp_path / f"structural-template-{i}.cif"))
        assert len(structure[0]) == 1
        residues = list(structure[0][0])
        assert gemmi.one_letter_code([r.name for r in residues]) == sequence
        for residue in residues:
            assert all(a.pos.z == offset for a in residue)
            assert {a.name for a in residue} <= {"N", "CA", "C", "O", "CB"}
            if residue.name == "GLY":
                assert "CB" not in {a.name for a in residue}


def test_separate_templates_disable_pose_and_apo_keeps_only_query_chain(tmp_path):
    job = build(binder_sequence="AAAA", targets=["AAAA"])
    spec = specification()
    spec["inter_chain"] = False
    args, _ = prepare_structural_template(job, spec, tmp_path)
    assert "&" in args[0] and "+" not in args[0]
    job["sequences"] = job["sequences"][:1]
    args, info = prepare_structural_template(job, spec, tmp_path)
    assert info["coverage"] == {"A": 4}
    assert "@1" not in args[0]


def test_template_must_not_silently_replace_other_evidence(tmp_path):
    job = build(binder_sequence="AAAA", targets=["AAAA"])
    job["sequences"][0]["protein"]["templates"] = [{"mmcif": "another prior"}]
    with pytest.raises(ValueError, match="replace entity templates silently"):
        prepare_structural_template(job, specification(), tmp_path)
    job["sequences"][0]["protein"]["templates"] = []
    job["sequences"][0]["protein"]["sequence"] = "AAA"
    with pytest.raises(ValueError, match="length differs"):
        prepare_structural_template(job, specification(), tmp_path)


def test_masked_initial_design_query_does_not_reveal_reference_identities(tmp_path):
    job = build(binder_sequence="XGXV", targets=["AAAA"])
    before = copy.deepcopy(job)
    _, metadata = prepare_structural_template(job, specification(), tmp_path)
    template = gemmi.read_structure(str(tmp_path / "structural-template-0.cif"))
    assert gemmi.one_letter_code([r.name for r in template[0][0]]) == "XGXV"
    assert job == before
    assert metadata["coverage"]["A"] == 4
