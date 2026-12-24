import csv
import json
from pathlib import Path

import pytest

from proteinhunters.workflows import generate, predict

ROOT = Path(__file__).resolve().parents[1]


def test_main_columns_are_the_recorded_contract():
    """MAIN_COLUMNS is a contract, not a guess: it must equal what
    compatibility/beta-reference.json records, in the recorded order."""
    recorded = json.loads((ROOT / "tests/fixtures/public-contract.json").read_text())
    assert list(generate.MAIN_COLUMNS) == recorded["schema"]["columns"]
    assert len(generate.MAIN_COLUMNS) == 34


def test_main_columns_match_the_reference_runs_header():
    "Validate and process the requested operation."
    header = (
        (ROOT / "tests/fixtures/reference-high-quality-header.csv")
        .read_text()
        .splitlines()[0]
    )
    assert header.split(",") == list(generate.MAIN_COLUMNS)


def test_the_results_csv_is_written_in_contract_order(tmp_path):
    """Not alphabetical, and not inferred from whichever keys a row happens to carry:
    an absent column is written empty and a key outside the contract is dropped."""
    path = tmp_path / "high_quality_designs.csv"
    generate.write_csv(
        path,
        [{"binder_seq": "ACDE", "iptm": 0.91, "run_id": "0", "apo_checked": True}],
        generate.MAIN_COLUMNS,
    )
    rows = list(csv.reader(path.read_text().splitlines()))
    assert rows[0] == list(generate.MAIN_COLUMNS)
    assert rows[0] != sorted(rows[0]), "the header must not be sorted alphabetically"
    row = dict(zip(rows[0], rows[1]))
    assert (row["binder_seq"], row["iptm"], row["run_id"]) == ("ACDE", "0.91", "0")
    assert "apo_checked" not in row, "a non-contract key must not become a column"

    assert row["ipsae_min"] == "" and row["id"] == "" and row["ipae"] == ""


def test_a_nucleic_row_and_a_protein_row_get_the_same_header(tmp_path):
    """The inferred header made the two disagree about their own columns."""
    headers = []
    for row in (
        {"binder_seq": "ACDE", "alanine_percentage": 0.1},
        {"binder_seq": "ACGT", "nucleic_type": "dna"},
    ):
        path = tmp_path / f"{row['binder_seq']}.csv"
        generate.write_csv(path, [row], generate.MAIN_COLUMNS)
        headers.append(path.read_text().splitlines()[0])
    assert headers[0] == headers[1] == ",".join(generate.MAIN_COLUMNS)


def test_the_summary_csv_keeps_its_inferred_header(tmp_path):
    """summary_all_runs.csv has no recorded contract - its columns depend on --cycles -
    so it is still described by its own rows."""
    path = tmp_path / "summary_all_runs.csv"
    generate.write_csv(path, [{"run_id": "0", "best_cycle": 2}])
    assert path.read_text().splitlines()[0] == "best_cycle,run_id"


@pytest.mark.parametrize(
    "flag,default",
    [
        ("mpnn_temperature", 0.1),
        ("mpnn_seed", 111),
        ("omit_aa", "C"),
        ("exclude_p", True),
        ("alanine_bias", "auto"),
        ("alanine_bias_start", -0.5),
        ("alanine_bias_end", -0.1),
        ("max_alanine_percentage", 0.2),
        ("high_iptm_threshold", 0.8),
        ("high_plddt_threshold", 0.8),
        ("apo_rmsd_threshold", 2.5),
        ("apo_plddt_threshold", 0.8),
        ("no_homo_repeat_filter", False),
    ],
)
def test_each_new_flag_defaults_to_the_value_it_replaced(flag, default):
    """Making a behaviour configurable must not change it."""
    args = generate.build_parser().parse_args(
        [
            "--output",
            "out",
            "--model",
            "boltz2",
            "--workflow",
            "percent_x",
            "--input",
            "j",
        ]
    )
    assert getattr(args, flag) == default


def test_the_reference_spellings_are_accepted():
    """compatibility/reference.json records these names; using them is what improves
    the recorded CLI coverage."""
    args = generate.build_parser().parse_args(
        [
            "--output",
            "out",
            "--model",
            "boltz2",
            "--workflow",
            "percent_x",
            "--input",
            "j",
            "--temperature",
            ".3",
            "--mpnn_seed",
            "7",
            "--omit_AA",
            "CW",
            "--alanine_bias",
            "on",
            "--alanine_bias_start",
            "-.9",
            "--alanine_bias_end",
            "-.2",
            "--max_alanine_percentage",
            ".3",
            "--high_iptm_threshold",
            ".7",
            "--high_plddt_threshold",
            ".6",
            "--apo_rmsd_threshold",
            "3",
            "--no_homo_repeat_filter",
        ]
    )
    assert (args.mpnn_temperature, args.mpnn_seed, args.omit_aa) == (0.3, 7, "CW")
    assert (args.alanine_bias, args.alanine_bias_start, args.alanine_bias_end) == (
        "on",
        -0.9,
        -0.2,
    )
    assert (args.max_alanine_percentage, args.high_iptm_threshold) == (0.3, 0.7)
    assert (args.high_plddt_threshold, args.apo_rmsd_threshold) == (0.6, 3.0)
    assert args.no_homo_repeat_filter is True


def test_proline_omission_in_the_first_cycle_can_be_switched_off():
    parse = generate.build_parser().parse_args
    base = [
        "--output",
        "out",
        "--model",
        "boltz2",
        "--workflow",
        "percent_x",
        "--input",
        "j",
    ]
    assert parse(base).exclude_p is True
    assert parse(base + ["--no-exclude-P"]).exclude_p is False


def test_the_defaults_reproduce_the_previous_omit_and_bias_strings():
    """Rebuild the two derived strings exactly as one_design does, from the parser's
    own defaults, and check they are what the literals produced."""
    args = generate.build_parser().parse_args(
        [
            "--output",
            "out",
            "--model",
            "boltz2",
            "--workflow",
            "percent_x",
            "--input",
            "j",
            "--cycles",
            "8",
        ]
    )
    omit = [
        ",".join(
            [
                p
                for p in (args.omit_aa, "P" if cycle == 0 and args.exclude_p else "")
                if p
            ]
        )
        for cycle in range(args.cycles)
    ]
    assert omit[0] == "C,P" and set(omit[1:]) == {"C"}
    start, end = args.alanine_bias_start, args.alanine_bias_end
    bias = [
        f"A:{start - cycle / (args.cycles - 1) * (start - end)}"
        for cycle in range(args.cycles)
    ]
    assert bias == [f"A:{-0.5 - cycle / 7 * (-0.5 - -0.1)}" for cycle in range(8)]


@pytest.mark.parametrize(
    "argv,message",
    [
        (["--temperature", "0"], "temperature"),
        (["--mpnn_seed", "-1"], "seed"),
        (["--high_iptm_threshold", "1.5"], "thresholds"),
        (["--apo_rmsd_threshold", "0"], "RMSD"),
    ],
)
def test_an_out_of_range_knob_is_refused(argv, message, tmp_path, capsys):
    base = [
        "--output",
        str(tmp_path / "out"),
        "--model",
        "boltz2",
        "--workflow",
        "percent_x",
        "--input",
        "j",
        "--binary",
        "b",
        "--weights-root",
        "w",
        "--mpnn-python",
        "p",
        "--mpnn-entrypoint",
        "e",
    ]
    with pytest.raises(SystemExit):
        generate.main(base + argv)
    assert message in capsys.readouterr().err


def _cyclic_design(tmp_path, model):
    """The smallest check_design input that reaches the bonded guard."""
    design = tmp_path / model
    design.mkdir()
    sequence = "ACDEFGHIKLMNPQ"
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": sequence}},
            {"protein": {"id": "B", "sequence": "AAAA"}},
        ],
        "bondedAtomPairs": [[["A", 14, "C"], ["A", 1, "N"]]],
    }
    (design / "prediction_input.json").write_text(json.dumps(job))
    (design / "generated.fasta").write_text(">d\n" + sequence + "\n")
    import hashlib

    targets = job["sequences"][1:]
    (design / "configuration.json").write_text(
        json.dumps(
            {
                "model": model,
                "cyclic": True,
                "target_components_unchanged_sha256": hashlib.sha256(
                    json.dumps(targets, sort_keys=True).encode()
                ).hexdigest(),
            }
        )
    )
    return design


@pytest.mark.parametrize("model", sorted(predict.BONDED_READERS))
def test_a_cyclic_job_is_accepted_by_a_model_that_folds_the_bond_closed(
    tmp_path, model
):
    predict.check_design(_cyclic_design(tmp_path, model), model, "self")


@pytest.mark.parametrize(
    "model",
    ("chai1", "intellifold2", "rosettafold3", "openbind0"),
)
def test_a_cyclic_job_is_refused_unless_the_bond_is_shown_to_change_the_fold(
    tmp_path, model
):
    """The first three stay open either way; the last three close untold, so the SFTI-1 case
    cannot show they read the bond. Both are refused - proven-dropped and undetermined."""
    with pytest.raises(ValueError, match="polymer-polymer bond"):
        predict.check_design(_cyclic_design(tmp_path, model), model, "self")


@pytest.mark.parametrize("model", sorted(generate.GRADIENT_MODELS))
def test_cyclic_relative_encoding_is_validated_separately_from_an_explicit_bond(
    tmp_path, model
):
    from proteinhunters.gradients import CYCLIC_RELPOS_FEATURE

    design = _cyclic_design(tmp_path, model)
    job_path = design / "prediction_input.json"
    job = json.loads(job_path.read_text())
    del job["bondedAtomPairs"]
    job["sequences"][0]["protein"]["cyclic"] = True
    job_path.write_text(json.dumps(job))
    if model in CYCLIC_RELPOS_FEATURE:
        predict.check_design(design, model, "self")
    else:
        with pytest.raises(ValueError, match="wrapped cyclic positional encoding"):
            predict.check_design(design, model, "self")


def test_export_failure_marks_the_campaign_incomplete_and_fails_the_command(
    tmp_path, monkeypatch
):
    import contextlib
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setenv("PROTEINHUNTERS_MSA_CACHE", str(tmp_path / "empty-msa-cache"))
    monkeypatch.setenv(
        "PROTEINHUNTERS_MSA_BINARY", str(tmp_path / "missing-msa-search")
    )

    @contextlib.contextmanager
    def started(*args, **kwargs):
        yield

    def fail_export(*args):
        raise OSError("export disk full")

    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "GPU-fixture"
    )
    monkeypatch.setattr(
        generate, "NativeSession", lambda *args, **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        generate, "MpnnSession", lambda *args, **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(generate, "started_workers", started)
    monkeypatch.setattr(
        generate,
        "one_design",
        lambda *args, **kwargs: ({"complete": True}, [], [{"binder_seq": "ACD"}]),
    )
    monkeypatch.setattr(generate, "export_designs", fail_export)
    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="Generation or export failed"):
        generate.main(
            [
                "--target-seq",
                "ACDE",
                "--binder-length",
                "3",
                "--model",
                "boltz2",
                "--designs",
                "1",
                "--output",
                str(output),
                "--no-mpnn-native",
                "--msa-mode",
                "single",
                "--binary",
                "b",
                "--weights-root",
                "w",
                "--mpnn-python",
                "p",
                "--mpnn-entrypoint",
                "e",
            ]
        )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["accepted"] == 1
    assert summary["all_complete"] is False
    assert summary["exports_complete"] is False
    assert "export disk full" in (output / "export_failure.json").read_text()


def test_the_antibody_redesign_seed_varies_with_both_seed_and_design_index():
    """Its initializer ignores both, so MPNN sampling has to carry the variation."""
    seeds = [
        generate.redesign_seed(111, "antibody", s, i)
        for s in (7, 11, 23, 31)
        for i in (0, 1)
    ]
    assert len(set(seeds)) == len(seeds)


def test_a_protein_redesign_seed_is_untouched():
    "Validate and process the requested operation."
    assert {
        generate.redesign_seed(111, "protein", s, i)
        for s in (7, 11, 23, 31)
        for i in (0, 1)
    } == {111}


def test_cycle_models_rotates_the_scoring_model_and_defaults_to_one():
    """--cycle-models rotates only the fold/score model; --model still drives the search."""
    from types import SimpleNamespace

    plain = SimpleNamespace(model="esmfold2", cycle_models=None)
    assert [generate.cycle_model(plain, c) for c in range(4)] == ["esmfold2"] * 4
    rot = SimpleNamespace(model="esmfold2", cycle_models=["esmfold2", "esmfold2_fast"])
    assert [generate.cycle_model(rot, c) for c in range(5)] == [
        "esmfold2",
        "esmfold2_fast",
        "esmfold2",
        "esmfold2_fast",
        "esmfold2",
    ]
