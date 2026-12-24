"""No CDR coordinates or antigen pose may leak into a framework template."""

import copy

import gemmi
import pytest

from proteinhunters.framework_template import (
    FRAMEWORK_TEMPLATE_MODELS,
    framework_template,
)
from proteinhunters.job_spec import build
from proteinhunters.model_catalog import MODELS
from proteinhunters.workflows.generate import (
    binder_job,
    build_parser,
    validate_antibody_template_default,
)
from proteinhunters.workflows.generate import main as generate


def source(tmp_path, sequence="ACDEFGHIK", chains=("H",)):
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for name in chains:
        chain = gemmi.Chain(name)
        for i, letter in enumerate(sequence):
            residue = gemmi.Residue()
            residue.name = gemmi.expand_one_letter(letter, gemmi.ResidueKind.AA)
            residue.seqid = gemmi.SeqId(i + 1, " ")
            for j, atom_name in enumerate(("N", "CA", "C", "O")):
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(atom_name[0])
                atom.pos = gemmi.Position(i * 10 + j, 0, 0)
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    path = tmp_path / "parent.pdb"
    structure.write_pdb(str(path))
    return path


def read(entry):
    return gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )


def test_cdr_atoms_and_other_chains_are_physically_removed(tmp_path):
    path = source(tmp_path, chains=("H", "B"))
    entry, info = framework_template(path, "ACDEFGHIK", {2, 3, 6}, chain="H")
    assert entry["queryIndices"] == [0, 1, 4, 5, 7, 8]
    assert entry["templateIndices"] == list(range(6))
    structure = read(entry)
    assert [c.name for c in structure[0]] == ["A"]
    xs = {a.pos.x for r in structure[0]["A"] for a in r}
    assert not xs & {i * 10 + j for i in (2, 3, 6) for j in range(4)}
    assert len(structure[0]["A"]) == 6
    assert info["masked_cdr_indices"] == [2, 3, 6]


def test_masked_template_carries_a_sequence_record_for_the_kept_residues(tmp_path):
    # Boltz-2 aligns a template through _entity_poly_seq and refuses one without it.
    path = source(tmp_path, chains=("H", "B"))
    entry, _ = framework_template(path, "ACDEFGHIK", {2, 3, 6}, chain="H")
    block = gemmi.cif.read_string(entry["mmcif"]).sole_block()
    recorded = list(block.find_values("_entity_poly_seq.mon_id"))
    kept = [residue.name for residue in read(entry)[0]["A"]]
    assert recorded == kept
    assert len(recorded) == 6


def test_missing_loop_residues_do_not_shift_framework_mapping(tmp_path):
    entry, _ = framework_template(source(tmp_path, "ACFGHIK"), "ACDEFGHIK", {2, 3, 6})
    assert entry["queryIndices"] == [0, 1, 4, 5, 7, 8]
    assert gemmi.one_letter_code([r.name for r in read(entry)[0]["A"]]) == "ACFGIK"


def test_scaffold_selection_can_exclude_linker_and_terminal_positions(tmp_path):
    entry, _ = framework_template(
        source(tmp_path), "ACDEFGHIK", {2, 3}, positions={0, 1, 2, 3, 4, 5}
    )
    assert entry["queryIndices"] == [0, 1, 4, 5]


def test_template_survives_cdr_redesign_without_touching_target(tmp_path):
    entry, _ = framework_template(source(tmp_path), "ACDEFGHIK", {2, 3, 6})
    job = build(binder_sequence="ACDEFGHIK", targets=["GGG"])
    job["sequences"][0]["protein"]["templates"] = [entry]
    before = copy.deepcopy(job)
    changed = binder_job(job, "ACWWFGWIK")
    assert job == before
    assert changed["sequences"][0]["protein"]["templates"] == [entry]
    assert changed["sequences"][1:] == before["sequences"][1:]


def test_explicit_template_errors_cannot_silently_degrade(tmp_path):
    with pytest.raises(ValueError, match="Select --framework-template-chain"):
        framework_template(source(tmp_path, chains=("H", "B")), "ACDEFGHIK", {2, 3})
    with pytest.raises(ValueError, match="framework identity differs"):
        framework_template(source(tmp_path), "WCDEFGHIK", {2, 3})
    with pytest.raises(ValueError, match="nonempty framework"):
        framework_template(source(tmp_path), "ACDEFGHIK", set(range(9)))
    with pytest.raises(ValueError, match="three aligned residues"):
        framework_template(source(tmp_path), "ACDEFGHIK", set(range(2, 9)))


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--model", "esmfold2"], "unsupported for: esmfold2"),
        (["--model", "esmfold2_fast"], "unsupported for: esmfold2_fast"),
        (["--cycle-template"], "cannot be combined with --cycle-template"),
        (["--workflow", "hallucination"], "Hallucination needs"),
    ],
)
def test_invalid_template_protocols_fail_before_gpu_startup(
    tmp_path, capsys, monkeypatch, extra, message
):
    from proteinhunters.workflows import generate as workflow

    original_defaults = workflow.apply_defaults

    def without_native_installation(args):
        original_defaults(args)
        for name in ("binary", "weights_root", "mpnn_python", "mpnn_entrypoint"):
            setattr(args, name, None)

    monkeypatch.setattr(workflow, "apply_defaults", without_native_installation)
    with pytest.raises(SystemExit) as exit_info:
        generate(
            [
                "--model",
                "openbind0",
                "--binder-type",
                "antibody",
                "--binder-seq",
                "ACDEFGHIK",
                "--target-seq",
                "GGG",
                "--cdr-positions",
                "3-4",
                "--framework-template",
                str(source(tmp_path)),
                "--output",
                str(tmp_path / "run"),
                *extra,
            ]
        )
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def policy_args(model="openbind0", *extra):
    return build_parser().parse_args(
        [
            "--model",
            model,
            "--binder-type",
            "antibody",
            "--output",
            "unused",
            *extra,
        ]
    )


@pytest.mark.parametrize("model", MODELS)
def test_antibody_default_requires_template_on_every_compatible_model(model):
    args = policy_args(model)
    if model in FRAMEWORK_TEMPLATE_MODELS:
        with pytest.raises(ValueError, match="defaults to single-sequence"):
            validate_antibody_template_default(args)
        args.framework_template = "parent.cif"
        validate_antibody_template_default(args)
    else:
        with pytest.raises(ValueError, match="unsupported for"):
            validate_antibody_template_default(args)
        args.no_framework_template = True
        validate_antibody_template_default(args)


def test_explicit_single_sequence_and_msa_override_the_template_default():
    validate_antibody_template_default(
        policy_args("openbind0", "--no-framework-template")
    )
    validate_antibody_template_default(
        policy_args("openbind0", "--framework-msa", "parent.a3m")
    )
    with pytest.raises(ValueError, match="conflicts"):
        validate_antibody_template_default(
            policy_args(
                "openbind0",
                "--framework-template",
                "parent.cif",
                "--no-framework-template",
            )
        )


def test_non_antibody_and_gradient_defaults_are_unchanged():
    validate_antibody_template_default(
        policy_args("openbind0", "--binder-type", "protein")
    )
    validate_antibody_template_default(policy_args("openbind0", "--workflow", "gumbel"))


def test_missing_default_scaffold_fails_before_creating_output(tmp_path, capsys):
    with pytest.raises(SystemExit) as info:
        generate(
            [
                "--model",
                "openbind0",
                "--binder-type",
                "antibody",
                "--binder-seq",
                "ACDEFGHIK",
                "--target-seq",
                "GGG",
                "--cdr-positions",
                "3-4",
                "--output",
                str(tmp_path / "run"),
                "--binary",
                "unused",
                "--weights-root",
                "unused",
                "--mpnn-python",
                "unused",
                "--mpnn-entrypoint",
                "unused",
            ]
        )
    assert info.value.code == 2
    assert "Supply --framework-template" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
