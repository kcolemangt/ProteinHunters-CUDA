import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "best_of_n", Path(__file__).resolve().parents[1] / "tools" / "best_of_n.py"
)
best_of_n = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(best_of_n)


def fake_generate(monkeypatch, outcomes):
    """Stand in for generate: outcomes maps seed -> (returncode, cycle_0_iptm or None)."""
    commands = []

    def run(command, env=None, check=False):
        commands.append(command)
        seed = int(command[command.index("--seed") + 1])
        output = Path(command[command.index("--output") + 1])
        status, value = outcomes[seed]
        if status == 0:
            (output / "campaign").mkdir(parents=True)
            with (output / "campaign" / "summary_all_runs.csv").open(
                "w", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=["run_id", "cycle_0_iptm"])
                writer.writeheader()
                writer.writerow({"run_id": "0", "cycle_0_iptm": value})
        return SimpleNamespace(returncode=status)

    monkeypatch.setattr(best_of_n.subprocess, "run", run)
    return commands


def test_keeps_the_run_with_the_higher_first_prediction(tmp_path, monkeypatch):
    commands = fake_generate(monkeypatch, {1: (0, 0.62), 2: (0, 0.91), 3: (0, 0.40)})
    status = best_of_n.main(
        [
            "--seeds",
            "1,2,3",
            "--steps",
            "50",
            "--output",
            str(tmp_path),
            "--",
            "--workflow",
            "hallucination",
        ]
    )
    record = json.loads((tmp_path / "selection.json").read_text())
    assert status == 0 and record["selected_seed"] == 2
    assert (tmp_path / "selected").resolve() == (tmp_path / "seed-2").resolve()
    assert [c["cycle_0_iptm"] for c in record["candidates"]] == [0.62, 0.91, 0.40]
    assert all("--hallucination-steps" in c and "50" in c for c in commands)
    assert commands[0][commands[0].index("--workflow") + 1] == "hallucination"


def test_a_failed_run_is_recorded_and_never_selected(tmp_path, monkeypatch):
    fake_generate(monkeypatch, {1: (1, None), 2: (0, 0.30)})
    assert (
        best_of_n.main(
            ["--seeds", "1,2", "--output", str(tmp_path), "--", "--model", "x"]
        )
        == 0
    )
    record = json.loads((tmp_path / "selection.json").read_text())
    assert record["selected_seed"] == 2
    assert record["candidates"][0]["returncode"] == 1


def test_every_run_failing_selects_nothing(tmp_path, monkeypatch):
    fake_generate(monkeypatch, {1: (1, None), 2: (1, None)})
    assert (
        best_of_n.main(
            ["--seeds", "1,2", "--output", str(tmp_path), "--", "--model", "x"]
        )
        == 1
    )
    assert (
        json.loads((tmp_path / "selection.json").read_text())["selected_seed"] is None
    )
    assert not (tmp_path / "selected").exists()


def test_a_tie_goes_to_the_earlier_seed():
    candidates = [
        {"seed": 5, "returncode": 0, "cycle_0_iptm": 0.8},
        {"seed": 6, "returncode": 0, "cycle_0_iptm": 0.8},
    ]
    assert best_of_n.best_candidate(candidates)["seed"] == 5


@pytest.mark.parametrize(
    "argv",
    [
        ["--seeds", "1", "--output", "o", "--", "--model", "x"],
        ["--seeds", "1,1", "--output", "o", "--", "--model", "x"],
        ["--seeds", "1,a", "--output", "o", "--", "--model", "x"],
        ["--seeds", "1,2", "--output", "o", "--", "--seed", "9"],
        ["--seeds", "1,2", "--output", "o", "--", "--hallucination-steps", "9"],
        ["--seeds", "1,2", "--output", "o"],
    ],
)
def test_invalid_arguments_are_refused_before_any_run(argv, monkeypatch, tmp_path):
    ran = fake_generate(monkeypatch, {})
    argv[argv.index("o")] = str(tmp_path / "o")
    with pytest.raises(SystemExit) as stop:
        best_of_n.main(argv)
    assert stop.value.code == 2 and ran == []
