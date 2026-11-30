"""Structural requirements must preserve identities and reject failed geometry."""

import hashlib
import json

import gemmi
import numpy as np
import pytest

from proteinhunters.constraints import Contact, Motif, Pocket, Requirements, positions
from proteinhunters.job_spec import build


def structure(path, *, shift=0, far_target=False, moved_motif=False):
    document = gemmi.Structure()
    document.add_model(gemmi.Model("1"))
    for name, count in (("A", 6), ("B", 2)):
        chain = gemmi.Chain(name)
        for i in range(count):
            residue = gemmi.Residue()
            residue.name = "ALA"
            residue.seqid = gemmi.SeqId(i + 1, " ")
            for atom_name, offset in (
                ("N", (0, 0, 0)),
                ("CA", (1, 1, 0)),
                ("C", (2, 0, 0)),
                ("CB", (1, 1, 1)),
            ):
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(atom_name[0])
                x = 3.8 * i + offset[0] + shift
                if name == "B":
                    x += 1 if not (far_target and i == 1) else 100
                if name == "A" and moved_motif and i == 3:
                    x += 12
                atom.pos = gemmi.Position(
                    x, offset[1], offset[2] + (3 if name == "B" else 0)
                )
                residue.add_atom(atom)
            chain.add_residue(residue)
        document[0].add_chain(chain)
    document.make_mmcif_document().write_file(str(path))
    return path


def test_motif_snapshot_is_portable_and_aligned_geometry_is_required(tmp_path):
    source = structure(tmp_path / "reference.cif")
    motif = Motif.read(source, "A", "1,4", "1,4", rmsd=0.5)
    requirements = Requirements(motif)
    requirements.validate(build(binder_length=6, targets=["AA"]))
    restored = Requirements.from_snapshot(
        json.loads(json.dumps(requirements.snapshot()))
    )
    source.unlink()
    translated = structure(tmp_path / "translated.cif", shift=20)
    assert restored.assess(translated, {"B"})["passed"]
    changed = structure(tmp_path / "changed.cif", moved_motif=True)
    assert not restored.assess(changed, {"B"})["passed"]
    assert restored.fixed == {0: "A", 3: "A"}


def test_contacts_and_every_requested_pocket_residue_are_checked(tmp_path):
    path = structure(tmp_path / "fold.cif", far_target=True)
    job = build(binder_length=6, targets=["AA"])
    near = Requirements(contacts=(Contact.parse("A:1,B:1@5"),))
    near.validate(job)
    assert near.assess(path, {"B"})["passed"]
    pocket = Requirements(pockets=(Pocket.parse("B:1-2@5"),))
    pocket.validate(job)
    result = pocket.assess(path, {"B"})
    assert not result["passed"]
    assert [check["passed"] for check in result["checks"]] == [True, False]
    assert result["penalty"] > 0


@pytest.mark.parametrize("text", ["0", "3-1", "1-3,3", "1,,2", "-1", "1-200000"])
def test_invalid_or_overlapping_positions_fail(text):
    with pytest.raises(ValueError, match=r"one-based|interval|nonoverlapping"):
        positions(text)


@pytest.mark.parametrize(
    "contact", ["B:1,C:2@8", "A:0,B:2@8", "A:1,B:2@nan", "A:1,B:2@0"]
)
def test_invalid_contacts_fail(contact):
    with pytest.raises(ValueError, match=r"contact|Contact"):
        Contact.parse(contact)


def test_missing_target_positions_are_not_silently_ignored():
    requirements = Requirements(pockets=(Pocket.parse("B:30@8"),))
    with pytest.raises(ValueError, match="exceeds chain"):
        requirements.validate(build(binder_length=6, targets=["AA"]))


def test_gradient_pairs_follow_native_asymmetry_indices(tmp_path):
    from proteinhunters.constraints import write_distance_groups

    class Features:
        def metadata(self, name):
            return 8

        def tensor(self, name, kind, length):
            return np.array([1] * 6 + [2] * 2)

    requirements = Requirements(
        contacts=(Contact.parse("A:2,B:2@8"),), pockets=(Pocket.parse("B:1@8"),)
    )
    groups = requirements.distance_groups(
        build(binder_length=6, targets=["AA"]),
        Features(),
        ef2=False,
        bin_centers=[2, 4, 8],
    )
    assert groups[0]["pairs"] == [(1, 7)]
    assert groups[1]["pairs"] == [(i, 6) for i in range(6)]
    path = write_distance_groups(tmp_path / "restraints.txt", groups)
    assert path.read_text().startswith("PH_DISTANCE_RESTRAINTS 1 2\n")


def test_interface_distance_uses_actual_atoms_and_missing_chains_fail(tmp_path):
    from proteinhunters.constraints import chain_contact_distance

    path = structure(tmp_path / "fold.cif")
    assert 0 < chain_contact_distance(path, ("B",)) < 5
    with pytest.raises(ValueError, match="containing chain"):
        chain_contact_distance(path, ("C",))


def test_motif_snapshot_rejects_coordinates_with_wrong_dimensions(tmp_path):
    motif = Motif.read(structure(tmp_path / "reference.cif"), "A", "1,4", "1,4")
    snapshot = Requirements(motif).snapshot()
    snapshot["motif"]["backbone"] = [0.0] * 6
    with pytest.raises(ValueError, match="Malformed motif"):
        Requirements.from_snapshot(snapshot)


def test_export_embeds_motif_and_rejects_mutated_fixed_identity(tmp_path):
    from proteinhunters.objectives import TargetPlan
    from proteinhunters.workflows import generate, predict

    source = structure(tmp_path / "reference.cif")
    motif = Motif.read(source, "A", "1,4", "1,4")
    requirements = Requirements(motif)
    job = build(binder_sequence="AAAAAA", targets=["AA", "AA"])
    spec = {
        "requirements": requirements.snapshot(),
        "targets": TargetPlan.build(job, "bispecific").snapshot(),
    }
    digest = hashlib.sha256(
        json.dumps(job["sequences"][1:], sort_keys=True).encode()
    ).hexdigest()
    exported = generate.export_designs(
        tmp_path, job, [{"binder_seq": "AAAAAA"}], digest, "boltz2", design_spec=spec
    )
    source.unlink()
    design = tmp_path / "exports/design-000"
    assert exported == [str(design)]
    _, config, _, _, _ = predict.check_design(design, "alphafold3", "independent")
    assert (
        config["design_spec"]["requirements"]["motif"]["source_sha256"]
        == motif.source_sha256
    )
    changed = json.loads((design / "prediction_input.json").read_text())
    changed["sequences"][0]["protein"]["sequence"] = "CAAAAA"
    (design / "prediction_input.json").write_text(json.dumps(changed))
    (design / "generated.fasta").write_text(">binder\nCAAAAA\n")
    with pytest.raises(ValueError, match="protected motif"):
        predict.check_design(design, "alphafold3", "independent")


def test_independent_prediction_refolds_all_saved_contexts_without_restraints(
    tmp_path, monkeypatch
):
    from proteinhunters.objectives import TargetPlan
    from proteinhunters.workflows import predict

    reference = structure(tmp_path / "reference.cif")
    requirements = Requirements(Motif.read(reference, "A", "1,4", "1,4"))
    job = build(binder_sequence="AAAAAA", targets=["AA", "AA"])
    seen = []

    class Worker:
        def predict(self, raw, output, **kwargs):
            context = json.loads(raw)
            ids = [entity["protein"]["id"] for entity in context["sequences"]]
            seen.append(ids)
            assert "distance_restraints" not in kwargs and "soft_input" not in kwargs
            return {"ids": ids, "provenance": {"client_seconds": 1.0}}

    def publish(result, directory, name, **kwargs):
        document = gemmi.read_structure(str(reference))
        if "C" in result["ids"]:
            chain = document[0]["B"].clone()
            chain.name = "C"
            document[0].add_chain(chain)
        if "B" not in result["ids"]:
            document[0].remove_chain("B")
        path = directory / (name + ".cif")
        document.make_mmcif_document().write_file(str(path))
        return path, {
            "iptm": 0.9,
            "ipsae": 0.8,
            "plddt": 0.9,
            "per_target_confidence": {"B": {"iptm": 0.9}, "C": {"iptm": 0.2}},
        }

    monkeypatch.setattr(predict, "publish_fold", publish)
    result, _, _ = predict.fold_target_contexts(
        Worker(),
        job,
        "AAAAAA",
        tmp_path / "contexts",
        plan=TargetPlan.build(job, "bispecific"),
        requirements=requirements,
        seed=7,
        recycles=3,
        retention="standard",
    )
    assert seen == [["A", "B", "C"], ["A", "B"], ["A", "C"]]
    assert result["iptm"] == 0.2
    assert result["seconds"] == 3.0 and result["requirements_passed"]
