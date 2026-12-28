"""Unsupported or malformed input is refused with a parser error, not accepted or a traceback."""

import pytest

from proteinhunters.workflows import generate

ANTIBODY = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
TARGET = "MKTWHHHHHHGSGSEVQLVESGGGLVQPGGSLRLSCAAS"
BASE = ["--model", "boltz2", "--target-seq", TARGET, "--no-framework-template"]


def refused(argv, capsys, tmp_path):
    with pytest.raises(SystemExit) as stop:
        generate.main([*argv, "--output", str(tmp_path / "out")])
    assert stop.value.code == 2
    stderr = capsys.readouterr().err
    # The usage block lists every option, so only the final "error:" message can be asserted on.
    return stderr.rsplit("error:", 1)[-1]


def test_a_cyclic_antibody_is_refused(capsys, tmp_path):
    argv = BASE + [
        "--binder-type",
        "antibody",
        "--binder-seq",
        ANTIBODY,
        "--cdr-positions",
        "26-33,51-58,92-95",
        "--cyclic",
    ]
    error = refused(argv, capsys, tmp_path)
    assert "--cyclic" in error and "antibody" in error


def test_an_antibody_needs_a_parent_sequence_not_a_length(capsys, tmp_path):
    argv = BASE + [
        "--binder-type",
        "antibody",
        "--binder-length",
        "120",
        "--cdr-positions",
        "26-33,51-58,92-95",
    ]
    error = refused(argv, capsys, tmp_path)
    assert "--binder-seq" in error


def test_a_cdr_range_past_the_sequence_is_a_parser_error(capsys, tmp_path):
    argv = BASE + [
        "--binder-type",
        "antibody",
        "--binder-seq",
        ANTIBODY,
        "--cdr-positions",
        "26-33,51-58,500-510",
    ]
    error = refused(argv, capsys, tmp_path)
    assert "outside sequence" in error


def parsed(extra):
    parser = generate.build_parser()
    argv = ["--model", "boltz2", "--output", "out", *extra]
    return parser, parser.parse_args(argv), argv


@pytest.mark.parametrize(
    "extra,expected",
    [
        (["--learning-rate", "0.5"], ["--hallucination-lr"]),
        (["--hallucination-lr", "0.2"], ["--hallucination-lr"]),
        (["--hallucination-steps", "0"], ["--hallucination-steps"]),
        (["--hallucination-w-apo", "0"], ["--hallucination-w-apo"]),
        (["--optimization-steps", "125"], ["--hallucination-steps"]),
    ],
)
def test_a_set_search_option_is_reported_when_cycling_ignores_it(extra, expected):
    parser, args, argv = parsed(["--workflow", "cycling", *extra])
    assert generate.ignored_search_options(parser, args, argv) == expected


def test_nothing_is_reported_for_hallucination_or_when_unset():
    parser, args, argv = parsed(
        ["--workflow", "hallucination", "--learning-rate", "0.5"]
    )
    assert generate.ignored_search_options(parser, args, argv) == []
    parser, args, argv = parsed(["--workflow", "cycling"])
    assert generate.ignored_search_options(parser, args, argv) == []


def test_an_unknown_model_lists_the_available_ones(capsys, tmp_path):
    argv = ["--model", "no_such_model", "--target-seq", TARGET, "--binder-length", "10"]
    error = refused(argv, capsys, tmp_path)
    assert "unknown --model 'no_such_model'" in error
    assert "boltz2" in error


def test_ignored_search_options_supports_both_argparse_return_shapes(monkeypatch):
    parser, args, argv = parsed(
        ["--workflow", "cycling", "--hallucination-st=0", "--learning-rate", "0.2"]
    )
    expected = ["--hallucination-steps", "--hallucination-lr"]
    # Current interpreter's argparse._parse_optional() (list of 4-tuples on 3.12.14+ / 3.13+)
    assert generate.ignored_search_options(parser, args, argv) == expected

    # Pre-3.12.14 argparse._parse_optional() (single 3-tuple or None)
    original = parser._parse_optional

    def legacy_parse_optional(token):
        result = original(token)
        if isinstance(result, list):
            if len(result) == 1:
                action, option_string, _sep, explicit_arg = result[0]
                return (action, option_string, explicit_arg)
            return None
        return result

    monkeypatch.setattr(parser, "_parse_optional", legacy_parse_optional)
    assert generate.ignored_search_options(parser, args, argv) == expected
    assert (
        generate.ignored_search_options(
            parser, args, ["--workflow", "cycling", "--", "--hallucination-lr", "0.2"]
        )
        == []
    )
