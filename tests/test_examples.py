"""The shipped examples must stay runnable commands, not decoration.

Each one is parsed by the real CLI parser, so a renamed or removed flag fails
here rather than in a user's first run.
"""

import importlib.util
import shlex
from pathlib import Path

import pytest

from proteinhunters.gradients import CYCLIC_RELPOS_FEATURE
from proteinhunters.workflows.generate import build_parser

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "examples" / "run_proteinhunters.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_proteinhunters", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXAMPLES = _runner().EXAMPLES
DESCRIPTIONS = _runner().DESCRIPTIONS


def test_the_runner_covers_every_modality_and_workflow():
    assert set(EXAMPLES) >= {
        "protein_binder",
        "multimer_target",
        "small_molecule",
        "dna_target",
        "rna_target",
        "cyclic",
        "antibody_cdr",
        "refine_binder",
        "hallucination",
        "gumbel",
        "predict",
        "motif_scaffold",
        "dual_target",
        "bispecific",
    }


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_is_a_command_the_cli_accepts(name):
    command = shlex.split(EXAMPLES[name])
    assert command[0] in {"proteinhunters-generate", "proteinhunters-predict"}
    if command[0] != "proteinhunters-generate":
        assert "--design" in command and "--output" in command
        return
    args = build_parser().parse_args(command[1:])
    assert args.output and args.model and args.workflow


def test_the_cyclic_example_names_a_model_that_closes_the_ring():
    """--cyclic is refused for a model whose trunk ignores the wrap."""
    args = build_parser().parse_args(shlex.split(EXAMPLES["cyclic"])[1:])
    assert args.cyclic
    assert args.model in CYCLIC_RELPOS_FEATURE


def test_no_example_names_a_path_the_checkout_resolves():
    """The point of the examples is that boilerplate is gone; keep it gone."""
    resolved = (
        "--binary",
        "--weights-root",
        "--mpnn-python",
        "--mpnn-entrypoint",
        "--featurizer",
        "--gradient-binary",
    )
    for name, command in EXAMPLES.items():
        for flag in resolved:
            assert flag not in command, f"{name} names {flag}"


def test_shipped_motif_reference_has_the_selected_atoms_and_fits_binder():
    from proteinhunters.constraints import Motif, Requirements
    from proteinhunters.job_spec import build

    motif = Motif.read(
        ROOT / "examples/design/motif-reference.cif", "A", "5-7,18-20", None
    )
    Requirements(motif).validate(build(binder_length=32, targets=["ACDE"]))
    assert len(motif.fixed) == 6


def test_every_example_is_described_in_the_listing(capsys):
    runner = _runner()
    assert set(DESCRIPTIONS) == set(EXAMPLES)
    import sys

    old = sys.argv
    sys.argv = ["run_proteinhunters.py"]
    try:
        assert runner.main() == 0
    finally:
        sys.argv = old
    listing = capsys.readouterr().out
    for name, text in DESCRIPTIONS.items():
        assert name in listing and text in listing
    grouped = [name for _, names in runner.GROUPS for name in names]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == set(EXAMPLES)
    for heading, _ in runner.GROUPS:
        assert heading in listing
