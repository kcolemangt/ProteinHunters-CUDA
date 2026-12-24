"""Preflight failures must explain missing prerequisites before a GPU run."""

import json
from pathlib import Path

import pytest

from proteinhunters import doctor
from proteinhunters.model_catalog import BASE, MODELS


def write(path, data=b"fixture", executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if executable:
        path.chmod(0o755)


@pytest.fixture
def installed(tmp_path):
    native = tmp_path / "native/colabfold-cuda"
    for binary in ("cf-af3", "cf-ef2", "cf-mpnn"):
        write(native / binary, executable=True)
    for name in (
        "proteinmpnn_v_48_020.bin",
        "solublempnn_v_48_020.bin",
        "periodic_table.bin",
    ):
        write(native / "mpnn/weights" / name)
    name, remote, revision = MODELS["boltz2"]
    directory = tmp_path / "weights" / ("af3am-" + name)
    write(directory / Path(remote).name)
    write(directory / ".source", (BASE + revision + "/" + remote).encode())
    return tmp_path


def test_native_mpnn_needs_no_torch_environment_and_doctor_starts_no_workers(
    installed, monkeypatch
):
    def no_process(*args, **kwargs):
        pytest.fail("Preflight started a subprocess without --gpu")

    monkeypatch.setattr(doctor.subprocess, "run", no_process)
    report = doctor.inspect_installation(installed)
    assert report["ready"]
    assert any(check["name"] == "mpnn" for check in report["checks"])


def test_a_missing_startup_blob_is_not_reported_as_ready(installed):
    (installed / "native/colabfold-cuda/mpnn/weights/proteinmpnn_v_48_020.bin").unlink()
    report = doctor.inspect_installation(installed)
    assert not report["ready"]
    assert "mpnn_python" in {
        check["name"] for check in report["checks"] if not check["ok"]
    }


def test_prediction_does_not_require_mpnn(installed):
    (installed / "native/colabfold-cuda/cf-mpnn").unlink()
    assert doctor.inspect_installation(installed, workflow="predict")["ready"]


def test_empty_weights_fail_preflight(installed):
    directory = installed / "weights/af3am-boltz2"
    (directory / "boltz2.int8.bin.zst").write_bytes(b"")
    assert not doctor.inspect_installation(installed)["ready"]


def test_gumbel_and_cyclic_gates_match_the_workflow(installed):
    report = doctor.inspect_installation(
        installed, model="chai1", workflow="gumbel", cyclic=True
    )
    failed = {check["name"] for check in report["checks"] if not check["ok"]}
    assert {"workflow", "cyclic_relpos"} <= failed


def test_optional_antibody_tools_are_reported_separately(installed, monkeypatch):
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    report = doctor.inspect_installation(installed, antibody_auto=True)
    assert not report["ready"]
    assert {check["name"] for check in report["checks"] if not check["ok"]} == {
        "hmmscan"
    }


def test_json_cli_has_machine_readable_failure_status(installed, capsys):
    (installed / "native/colabfold-cuda/cf-af3").unlink()
    with pytest.raises(SystemExit, match="1"):
        doctor.main(["--root", str(installed), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["ready"] is False
    assert report["schema_version"] == 1


def test_model_list_needs_no_checkout(capsys):
    doctor.main(["--list-models"])
    models = json.loads(capsys.readouterr().out)
    assert len(models) == 11
    assert models["openfold3"]["cycling"]
    assert models["protenix1"]["cycling"]
    assert models["esmfold2"]["cycling"]
    assert models["esmfold2"]["percent_x"]
    assert models["esmfold2"]["hallucination"]
    assert models["esmfold2"]["gumbel"] is True
    assert models["esmfold2_fast"]["gumbel"] is True
    assert models["chai1"]["gumbel"] is False


def test_percent_x_alias_works_in_doctor(installed):
    report = doctor.inspect_installation(installed, workflow="percent_x")
    assert report["ready"]
    assert report["workflow"] == "cycling"
