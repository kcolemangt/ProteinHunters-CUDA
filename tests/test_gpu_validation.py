"""The release execution gate must retain exclusions and reap timed-out workers."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_gpu", ROOT / "tools/validate_gpu.py"
)
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


def test_gpu_timeout_terminates_its_own_session_and_reaps_the_parent(
    tmp_path, monkeypatch
):
    if os.name != "posix":
        pytest.skip("GPU validator targets Linux process groups")
    kill = validation.os.killpg
    groups = []

    def terminate(group, sig):
        groups.append(group)
        return kill(group, sig)

    monkeypatch.setattr(validation.os, "killpg", terminate)
    with pytest.raises(subprocess.TimeoutExpired):
        validation.execute(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path / "run.log",
            0.05,
        )
    assert groups and all(group != os.getpgrp() for group in groups)
    with pytest.raises(ProcessLookupError):
        os.kill(groups[0], 0)


def test_unsupported_gumbel_combinations_are_explicitly_excluded():
    models = ["boltz2", "chai1", "esmfold2", "esmfold2_fast"]
    plan, excluded = validation.cases(models, ["percent_x", "gumbel"])
    assert len(plan) == 5
    assert {row["case"] for row in excluded} == {
        f"{model}-gumbel" for model in models[1:]
    }
    assert all("not counted as passing" in row["reason"] for row in excluded)
