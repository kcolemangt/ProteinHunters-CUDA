"""What a user must still spell out, and what the CLI now supplies."""

from proteinhunters.workflows.generate import build_parser

MINIMAL = [
    "--target-seq",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "--binder-length",
    "80",
    "--model",
    "boltz2",
    "--output",
    "runs/example",
]


def test_a_design_run_needs_only_the_target_binder_model_and_output():
    args = build_parser().parse_args(MINIMAL)
    assert args.workflow == "percent_x"
    assert args.gpu == 0
    assert args.designs and args.cycles and args.mpnn_samples


def test_the_other_workflows_are_still_one_flag_away():
    for workflow in ("gumbel", "hallucination"):
        args = build_parser().parse_args(MINIMAL + ["--workflow", workflow])
        assert args.workflow == workflow
