"""Exercise model selection through the prediction CLI without starting CUDA."""

import json
from pathlib import Path
from shutil import copyfile

import pytest

from proteinhunters.workflows import predict


class WorkerSelected(Exception):
    pass


@pytest.mark.parametrize(
    ("origin", "options", "expected_model", "expected_role"),
    [
        ("boltz2", [], "opendde", "auto"),
        ("openbind0", [], "opendde", "auto"),
        ("opendde", [], "opendde", "auto"),
        ("boltz2", ["--role", "independent"], "opendde", "independent"),
        (
            "boltz2",
            ["--role", "independent", "--model", "openfold3"],
            "openbind0",
            "independent",
        ),
        (
            "boltz2",
            ["--role", "independent", "--model", "openbind0"],
            "openbind0",
            "independent",
        ),
        ("opendde", ["--role", "independent"], "opendde", "independent"),
        (
            "boltz2",
            ["--role", "independent", "--model", "openbind0"],
            "openbind0",
            "independent",
        ),
        (
            "boltz2",
            ["--role", "independent", "--model", "chai1"],
            "chai1",
            "independent",
        ),
        ("boltz2", ["--role", "self"], "boltz2", "self"),
    ],
)
def test_predict_selects_default_or_explicit_model(
    tmp_path, monkeypatch, origin, options, expected_model, expected_role
):
    design = tmp_path / "design"
    design.mkdir()
    (design / "configuration.json").write_text(
        json.dumps({"recipe": {"model": origin}})
    )
    output = tmp_path / "prediction"

    def worker(binary, weights, model, **kwargs):
        assert model == expected_model
        raise WorkerSelected

    monkeypatch.setattr(predict, "NativeSession", worker)
    with pytest.raises(WorkerSelected):
        predict.main(
            [
                "--design",
                str(design),
                "--output",
                str(output),
                "--binary",
                "test-predictor",
                "--weights-root",
                "test-weights",
                *options,
            ]
        )
    invocation = json.loads((output / "invocation.json").read_text())
    assert invocation["model"] == expected_model
    assert invocation["role"] == expected_role


@pytest.mark.parametrize(
    ("origin", "expected_role"), [("boltz2", "independent"), ("opendde", "self")]
)
def test_default_validator_refold_records_the_role_for_each_origin(
    tmp_path, origin, expected_role
):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "design"
    for name in ("prediction_input.json", "generated.fasta"):
        copyfile(fixture / name, tmp_path / name)
    config = json.loads((fixture / "configuration.json").read_text())
    config["model"] = origin
    (tmp_path / "configuration.json").write_text(json.dumps(config))

    validator = predict.select_validation_model([tmp_path], None, "auto")
    _, _, _, _, record = predict.check_design(tmp_path, validator, "auto")
    assert record["prediction_model"] == "opendde"
    assert record["role"] == expected_role
    if expected_role == "self":
        validator = predict.select_validation_model([tmp_path], None, "independent")
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(tmp_path, validator, "independent")


def test_an_unknown_validation_model_lists_the_available_ones(tmp_path, capsys):
    design = tmp_path / "design"
    design.mkdir()
    (design / "configuration.json").write_text(
        json.dumps({"recipe": {"model": "boltz2"}})
    )
    with pytest.raises(SystemExit) as stop:
        predict.main(
            [
                "--design",
                str(design),
                "--output",
                str(tmp_path / "prediction"),
                "--role",
                "independent",
                "--model",
                "no_such_model",
            ]
        )
    assert stop.value.code == 2
    error = capsys.readouterr().err.rsplit("error:", 1)[-1]
    assert "unknown --model 'no_such_model'" in error
    assert "opendde" in error
