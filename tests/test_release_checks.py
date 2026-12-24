import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("bash") is None, reason="release runner requires Bash")
def test_release_runner_preserves_existing_parent_contents(tmp_path):
    parent = tmp_path / "existing"
    sentinels = []
    for name in ("repo", "dist", "wheel-env", "sdist-env", "sdist-src", "py39-env"):
        directory = parent / name
        directory.mkdir(parents=True)
        sentinel = directory / "keep.txt"
        sentinel.write_text(name)
        sentinels.append(sentinel)
    commands = tmp_path / "commands"
    commands.mkdir()
    git = commands / "git"
    git.write_text("#!/bin/sh\nexit 9\n")
    git.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "tools/run_release_checks.sh"), "HEAD", str(parent)],
        check=False,
        env={**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"]},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert all(path.read_text() == path.parent.name for path in sentinels)
    fresh = list(parent.glob("proteinhunters-release.*"))
    assert len(fresh) == 1
    assert (fresh[0] / "msa-cache").is_dir()


@pytest.mark.parametrize("status, expected_code", [("passed", 0), ("failed", 1)])
def test_release_record_exit_status_matches_failed_checks(
    tmp_path, status, expected_code
):
    commands = tmp_path / "commands"
    commands.mkdir()
    uv = commands / "uv"
    uv.write_text("#!/bin/sh\nprintf 'uv test-version\\n'\n")
    uv.chmod(0o755)
    (tmp_path / "dist").mkdir()
    (tmp_path / "results.tsv").write_text(f"example\t{status}\t0\texample.log\n")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/make_release_record.py"),
            "a" * 40,
            str(tmp_path),
        ],
        check=False,
        env={**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"]},
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected_code, result.stderr
    record = json.loads((tmp_path / "release-check-record.json").read_text())
    assert record["summary"][status] == 1
    assert record["summary"]["failed"] == int(status == "failed")


def test_gumbel_supports_rf3_with_native_unknown_residue_canonicalization():
    from proteinhunters.model_catalog import SOFT_MODELS

    assert {
        "opendde",
        "boltz2",
        "rosettafold3",
        "esmfold2",
        "esmfold2_fast",
    } <= SOFT_MODELS
    assert "chai1" not in SOFT_MODELS


def test_mpnn_omission_defaults_to_cysteine_and_allows_override():
    from proteinhunters.workflows.generate import build_parser

    parser = build_parser()
    arguments = ["--model", "boltz2", "--output", "unused"]
    assert parser.parse_args(arguments).omit_aa == "C"
    assert parser.parse_args(arguments + ["--omit-AA", ""]).omit_aa == ""


@pytest.fixture
def gpu_runner(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("GPU check runner requires Bash")
    commands = tmp_path / "commands"
    commands.mkdir()
    nvidia = commands / "nvidia-smi"
    nvidia.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--query-gpu=uuid' in sys.argv:\n"
        "    if '--id=4' not in sys.argv:\n"
        "        sys.exit(1)\n"
        "    print('GPU-test-a100')\n"
        "elif '--query-gpu=index,uuid' in sys.argv:\n"
        "    print('1, GPU-test-t1000\\n4, GPU-test-a100')\n"
        "else:\n"
        "    sys.exit(1)\n"
    )
    nvidia.chmod(0o755)
    audit = tmp_path / "invocations.jsonl"
    interpreters = {}
    for name in ("preferred-python", "legacy-python"):
        interpreter = commands / name
        interpreter.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys\n"
            "record = {'interpreter': pathlib.Path(sys.argv[0]).name,\n"
            "          'args': sys.argv[1:],\n"
            "          'conditioning_gpu': os.environ.get('PH_TEST_CONDITIONING_GPU'),\n"
            "          'recycle_gpu': os.environ.get('PH_TEST_RECYCLE_GPU')}\n"
            "with open(os.environ['GPU_RUNNER_AUDIT'], 'a') as stream:\n"
            "    stream.write(json.dumps(record) + '\\n')\n"
        )
        interpreter.chmod(0o755)
        interpreters[name] = interpreter
    environment = {
        **os.environ,
        "PATH": str(commands) + os.pathsep + os.environ["PATH"],
        "GPU_RUNNER_AUDIT": str(audit),
        "PH_PYTHON": str(interpreters["legacy-python"]),
    }
    environment.pop("PROTEINHUNTERS_TEST_PYTHON", None)

    def run(gpu, directory, *, preferred=False):
        env = dict(environment)
        if preferred:
            env["PROTEINHUNTERS_TEST_PYTHON"] = str(interpreters["preferred-python"])
        result = subprocess.run(
            ["bash", str(ROOT / "tools/run_gpu_checks.sh"), gpu, str(directory)],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        invocations = (
            [json.loads(line) for line in audit.read_text().splitlines()]
            if audit.exists()
            else []
        )
        return result, invocations

    return run


@pytest.mark.parametrize("gpu", ["4", "GPU-test-a100"])
@pytest.mark.parametrize("preferred", [False, True])
def test_gpu_runner_routes_every_check_to_one_card(
    tmp_path, gpu_runner, gpu, preferred
):
    directory = tmp_path / "new run"
    result, calls = gpu_runner(gpu, directory, preferred=preferred)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 4
    expected_interpreter = "preferred-python" if preferred else "legacy-python"
    assert all(call["interpreter"] == expected_interpreter for call in calls)
    assert all(call["conditioning_gpu"] == "GPU-test-a100" for call in calls)
    assert all(call["recycle_gpu"] == "GPU-test-a100" for call in calls)
    assert calls[0]["args"][-1] == "tests/test_gradient_conditioning_gpu.py"
    assert calls[1]["args"][-1] == "tests/test_gradient_recycles_gpu.py"
    assert calls[2]["args"] == [
        "tools/validate_gpu.py",
        "--gpu",
        "4",
        "--output",
        str(directory / "matrix"),
    ]
    assert calls[3]["args"] == [
        str(ROOT / "tools/make_gpu_record.py"),
        str(directory),
        "GPU-test-a100",
    ]
    statuses = [
        line.split("\t")[1]
        for line in (directory / "results.tsv").read_text().splitlines()
    ]
    assert statuses == ["passed"] * 3


def test_gpu_runner_resolves_relative_output_from_calling_directory(
    tmp_path, gpu_runner
):
    result, calls = gpu_runner("4", Path("new-relative-run"))
    assert result.returncode == 0, result.stderr
    directory = tmp_path / "new-relative-run"
    assert (directory / "results.tsv").is_file()
    assert calls[2]["args"][-1] == str(directory / "matrix")


@pytest.mark.parametrize("gpu", ["99", "104"])
def test_gpu_runner_invalid_index_fails_before_running_checks(
    tmp_path, gpu_runner, gpu
):
    result, calls = gpu_runner(gpu, tmp_path / "invalid")
    assert result.returncode != 0
    assert "cannot resolve GPU index" in result.stderr
    assert calls == []


def test_gpu_runner_preserves_existing_work_directory(tmp_path, gpu_runner):
    directory = tmp_path / "existing"
    for name, content in (
        ("results.tsv", "previous\tpassed\t9\tprevious.log\n"),
        ("matrix/report.json", '{"previous": true}\n'),
        ("matrix/keep.txt", "matrix sentinel"),
        ("logs/conditioning.log", "previous conditioning log"),
        ("keep.txt", "parent sentinel"),
    ):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    before = {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }
    result, calls = gpu_runner("4", directory)
    assert result.returncode != 0
    assert "new work directory" in result.stderr
    assert calls == []
    after = {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }
    assert after == before
