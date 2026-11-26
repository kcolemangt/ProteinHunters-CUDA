"""The shipped examples must stay runnable commands, not decoration.

Each one is parsed by the real CLI parser, so a renamed or removed flag fails
here rather than in a user's first run.
"""

import importlib.util
import re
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


def test_the_readme_test_counts_describe_one_suite():
    """README.md quotes pass/skip counts; they go stale as tests are added.

    The two pairs it quotes - with the native source and without - describe the
    same suite under different configuration, so they must sum to the same
    total. Updating one and leaving the other is the likely drift, and this
    catches it.

    Deliberately NOT compared against the running session's collected count,
    though that would be the stronger check: `len(session.items)` is 1 under
    the isolation job, doubled under --count=2 and a fraction under xdist, so
    the guard would fail in three CI jobs for reasons that have nothing to do
    with the README. An environment-dependent guard is the thing this suite
    spent its effort removing.

    When a count does change, re-measure both: run the suite in a checkout with
    native/ and in one without. A first pass at this README quoted the
    with-native numbers as though they were what a reader without it sees.
    """
    readme = (ROOT / "README.md").read_text()
    pairs = re.findall(r"(\d+)\s+pass(?:ed)?[^.\n]*?(\d+)\s+skip(?:ped)?", readme)
    assert len(pairs) >= 2, "README no longer states both counts; update this guard"
    totals = {int(passed) + int(skipped) for passed, skipped in pairs}
    assert len(totals) == 1, (
        f"README's pass/skip pairs {pairs} describe suites of different sizes "
        f"{sorted(totals)}; they are the same suite, so re-measure both."
    )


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
