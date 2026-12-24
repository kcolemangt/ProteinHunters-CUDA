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
    assert len(plan) == 7
    assert {row["case"] for row in excluded} == {"chai1-gumbel"}
    assert all("not counted as passing" in row["reason"] for row in excluded)


def test_candidate_native_build_selects_the_model_backend(tmp_path):
    for model, binary, gradient in (
        ("boltz2", "cf-af3", "design_server"),
        ("esmfold2", "cf-ef2", "ef2_design_server"),
        ("esmfold2_fast", "cf-ef2", "ef2_design_server"),
    ):
        flags = validation.native_flags(model, tmp_path, tmp_path / "grad")
        assert flags[flags.index("--binary") + 1] == str(tmp_path / binary)
        assert flags[flags.index("--gradient-binary") + 1] == str(
            tmp_path / "grad" / gradient
        )
    assert validation.native_flags("boltz2") == []


def test_sequence_only_antibody_check_explicitly_disables_framework_template():
    plan, _ = validation.cases(["boltz2"], ["percent_x"], extended=True)
    antibody = next(row for row in plan if row[0] == "boltz2-antibody")
    assert "--no-framework-template" in antibody[3]
