"""Target specification must letter chains correctly and refuse bad input."""

import pytest

from proteinhunters import job_spec
from proteinhunters.workflows.generate import binder_job, validate_input


def ids(job):
    return [next(iter(e.values()))["id"] for e in job["sequences"]]


def kinds(job):
    return [next(iter(e)) for e in job["sequences"]]


def test_binder_is_chain_a_and_targets_follow_in_order():
    job = job_spec.build(
        binder_length=12, targets=["ACD"], nucleic=[("dna", "ATGC")], ligand_ccd=["ATP"]
    )
    assert ids(job) == ["A", "B", "C", "D"]
    assert kinds(job) == ["protein", "protein", "dna", "ligand"]
    assert job["sequences"][0]["protein"]["sequence"] == "X" * 12


def test_a_colon_separated_target_becomes_several_chains():
    job = job_spec.build(binder_length=5, targets=["ACD:EFG:HIK"])
    assert ids(job) == ["A", "B", "C", "D"]
    assert [e["protein"]["sequence"] for e in job["sequences"][1:]] == [
        "ACD",
        "EFG",
        "HIK",
    ]


def test_chain_letters_continue_past_z():
    job = job_spec.build(binder_length=5, targets=["ACD"] * 30)
    assert ids(job)[:3] == ["A", "B", "C"] and ids(job)[25:28] == ["Z", "AA", "AB"]
    assert len(set(ids(job))) == 31


def test_ligands_carry_the_dialect_spelling():
    job = job_spec.build(binder_length=5, ligand_smiles=["CCO"], ligand_ccd=["ATP"])
    assert job["sequences"][1]["ligand"] == {"id": "B", "smiles": "CCO"}
    assert job["sequences"][2]["ligand"] == {"id": "C", "ccdCodes": ["ATP"]}


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (
            {"binder_length": 5, "binder_sequence": "ACD", "targets": ["ACD"]},
            "exactly one",
        ),
        ({"targets": ["ACD"]}, "exactly one"),
        ({"binder_length": 0, "targets": ["ACD"]}, "positive integer"),
        ({"binder_length": 5}, "at least one target"),
        ({"binder_length": 5, "targets": ["ACZ"]}, "not protein"),
        ({"binder_length": 5, "nucleic": [("dna", "AUGC")]}, "not dna"),
        ({"binder_length": 5, "nucleic": [("xna", "ATGC")]}, "dna or rna"),
        ({"binder_length": 5, "targets": ["  "]}, "empty"),
    ],
)
def test_bad_specifications_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        job_spec.build(**kwargs)


def test_whitespace_and_case_are_normalised():
    job = job_spec.build(binder_length=5, targets=[" acd\nefg "])
    assert job["sequences"][1]["protein"]["sequence"] == "ACDEFG"


def test_a_built_job_passes_workflow_validation():
    job = job_spec.build(binder_length=12, targets=["ACDEFGHIK"], ligand_smiles=["CCO"])
    assert validate_input(job) == 12


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_binder_is_declared_as_a_nucleic_entity(kind):
    """Declared as protein it folds as a protein chain and NAMPNN finds nothing."""
    job = job_spec.build(binder_length=20, targets=["ACD"], binder_kind=kind)
    binder = job["sequences"][0]
    assert set(binder) == {kind} and binder[kind]["id"] == "A"
    assert binder[kind]["sequence"] == "N" * 20


def test_a_protein_binder_is_unchanged_by_the_new_argument():
    assert job_spec.build(binder_length=5, targets=["ACD"]) == job_spec.build(
        binder_length=5, targets=["ACD"], binder_kind="protein"
    )


def test_an_unknown_binder_kind_is_refused():
    with pytest.raises(ValueError, match="protein, dna or rna"):
        job_spec.build(binder_length=5, targets=["ACD"], binder_kind="peptide")


def test_a_dna_binder_is_a_duplex_and_the_target_follows_both_strands():
    """boltz_ph folds a DNA binder as chains A and B; a lone strand has no helix."""
    job = job_spec.build(binder_length=20, targets=["ACD"], binder_kind="dna")
    kinds = [(next(iter(e)), e[next(iter(e))]["id"]) for e in job["sequences"]]
    assert kinds == [("dna", "A"), ("dna", "B"), ("protein", "C")]
    assert validate_input(job) == 20


def test_an_rna_binder_stays_single_stranded():
    job = job_spec.build(binder_length=20, targets=["ACD"], binder_kind="rna")
    kinds = [(next(iter(e)), e[next(iter(e))]["id"]) for e in job["sequences"]]
    assert kinds == [("rna", "A"), ("protein", "B")]


def test_the_partner_strand_follows_the_designed_one():
    """Two identical strands cannot base-pair, which is the reference's own bug."""
    job = binder_job(
        job_spec.build(binder_length=8, targets=["ACD"], binder_kind="dna"), "AAAACCGT"
    )
    assert job["sequences"][0]["dna"]["sequence"] == "AAAACCGT"
    assert job["sequences"][1]["dna"]["sequence"] == "ACGGTTTT"


def test_a_single_stranded_dna_binder_is_refused():
    job = job_spec.build(binder_length=8, targets=["ACD"], binder_kind="dna")
    del job["sequences"][1]
    with pytest.raises(ValueError, match="duplex"):
        validate_input(job)


def test_a_modified_target_residue_is_named_before_the_fold_binary_sees_it():
    """A PTM on a target reaches the fold binary, which fails with its own exit
    status part way through a design; validation names it up front instead."""
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "G" * 12}},
            {
                "protein": {
                    "id": "B",
                    "sequence": "MKTAYIAKQRQ",
                    "modifications": [{"ptmType": "SEP", "ptmPosition": 3}],
                }
            },
        ]
    }
    with pytest.raises(ValueError, match="Modified-residue design integration pending"):
        validate_input(job)


def test_binder_only_job_preserves_duplex_bonds_and_removes_target_bonds():
    from proteinhunters.job_spec import binder_only_job

    strands = [{"dna": {"id": chain, "sequence": "AT"}} for chain in ("A", "B")]
    target = {"protein": {"id": "C", "sequence": "AA"}}
    internal = [["A", 1, "P"], ["B", 2, "P"]]
    target_bond = [["C", 2, "C"], ["C", 1, "N"]]
    cross_bond = [["A", 1, "P"], ["C", 1, "N"]]
    job = {
        "sequences": strands + [target],
        "bondedAtomPairs": [internal, target_bond, cross_bond],
    }
    apo = binder_only_job(job)
    assert apo["sequences"] == strands
    assert apo["bondedAtomPairs"] == [internal]
    assert len(job["sequences"]) == len(job["bondedAtomPairs"]) == 3
    assert "bondedAtomPairs" not in binder_only_job({"sequences": strands})
