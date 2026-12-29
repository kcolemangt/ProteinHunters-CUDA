"""Exercise model selection through the prediction CLI without starting CUDA."""

import hashlib
import json
from argparse import Namespace
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pytest

from proteinhunters.workflows import generate, predict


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


def _minimal_job(seq="ACDE"):
    return {
        "sequences": [
            {"protein": {"id": "A", "sequence": seq}},
            {"protein": {"id": "B", "sequence": "EFGH"}},
        ]
    }


def _target_hash(job):
    return hashlib.sha256(
        json.dumps(job["sequences"][1:], sort_keys=True).encode()
    ).hexdigest()


def test_tuned_export_preserves_scoring_provenance_and_blocks_self_as_independent(
    tmp_path,
):
    job = _minimal_job("ACDE")
    accepted = [
        {
            "run_id": "0",
            "cycle": 1,
            "binder_seq": "ACDE",
            "binder_length": 4,
            "scoring_model": "opendde",
            "involved_models": ["boltz2", "opendde"],
        }
    ]
    exported = generate.export_designs(
        tmp_path, job, accepted, _target_hash(job), "boltz2"
    )
    design = Path(exported[0])

    # Direct role checks first so regressions fail immediately on the role decision
    _, _, _, _, val_auto = predict.check_design(design, "opendde", "auto")
    assert val_auto["role"] == "self"
    assert val_auto["originating_model"] == "boltz2"
    assert val_auto["involved_models"] == ["boltz2", "opendde"]

    # Explicit --role self is permitted for a non-origin cycle scorer
    _, _, _, _, val_self = predict.check_design(design, "opendde", "self")
    assert val_self["role"] == "self"

    with pytest.raises(
        ValueError,
        match=r"cannot perform independent validation.*involved models: boltz2, opendde",
    ):
        predict.check_design(design, "opendde", "independent")

    _, _, _, _, val_ind = predict.check_design(design, "chai1", "independent")
    assert val_ind["role"] == "independent"
    assert val_ind["involved_models"] == ["boltz2", "opendde"]

    with pytest.raises(ValueError, match="cannot perform self validation"):
        predict.check_design(design, "chai1", "self")

    cfg = json.loads((design / "configuration.json").read_text())
    assert cfg["model"] == "boltz2"
    assert cfg["scoring_model"] == "opendde"
    assert cfg["involved_models"] == ["boltz2", "opendde"]


@pytest.mark.parametrize("cycle1_carries_forward", [True, False])
def test_one_design_cycle_models_lineage_and_export_independence(
    tmp_path, monkeypatch, cycle1_carries_forward
):
    job = _minimal_job("AAA")
    args = Namespace(
        output=tmp_path,
        model="boltz2",
        cycle_models=["opendde", "chai1"],
        workflow="cycling",
        cycles=2,
        mpnn_samples=1,
        mpnn_draws=1,
        generation_recycles=1,
        percent_x=0,
        seed=0,
        binder_type="protein",
        mpnn_python="python",
        mpnn_entrypoint="mpnn.py",
        apo_check=False,
        high_iptm_threshold=0.7,
        high_plddt_threshold=0.7,
        max_alanine_percentage=0.5,
        binder_rg_threshold=18.5,
    )
    rgs = {}

    class Worker:
        def __init__(self, model):
            self.model = model

        def predict(self, raw, output, **kwargs):
            seq = json.loads(raw)["sequences"][0]["protein"]["sequence"]
            output.mkdir(parents=True)
            cif = output / "model.cif"
            cif.write_text("synthetic")
            rgs[str(cif)] = (
                25.0 if (seq == "DDD" and not cycle1_carries_forward) else 14.0
            )
            return {
                "structure": str(cif),
                "provenance": {"client_seconds": 0.01},
                "metrics": {"iptm": 0.85, "plddt": 0.90, "ipsae": 0.70},
            }

    cycle_seqs = iter([["DDD"], ["EEE"]])
    monkeypatch.setattr(
        generate,
        "redesign",
        lambda *a, **kw: (next(cycle_seqs), {"seconds": 0.01}),
    )
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, *a, **kw: (result["structure"], result["metrics"]),
    )
    monkeypatch.setattr(
        generate,
        "binder_rg",
        lambda path, seq: {"rg_angstrom": rgs[str(Path(path))]},
    )

    folders = {m: Worker(m) for m in ("boltz2", "opendde", "chai1")}
    _, _, accepted = generate.one_design(
        args, job, 0, folders, SimpleNamespace(environment={})
    )
    exported = [
        Path(p)
        for p in generate.export_designs(
            tmp_path, job, accepted, _target_hash(job), "boltz2"
        )
    ]

    if cycle1_carries_forward:
        assert len(accepted) == 2
        assert accepted[0]["scoring_model"] == "opendde"
        assert accepted[0]["involved_models"] == ["boltz2", "opendde"]
        assert accepted[1]["scoring_model"] == "chai1"
        assert accepted[1]["involved_models"] == ["boltz2", "opendde", "chai1"]

        # Cycle 1 export: chai1 has not touched it yet, so chai1 is still independent
        assert (
            predict.check_design(exported[0], "chai1", "independent")[4]["role"]
            == "independent"
        )
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(exported[0], "opendde", "independent")

        # Cycle 2 export: both opendde (carried forward) and chai1 (scored) are involved
        for involved in ("boltz2", "opendde", "chai1"):
            with pytest.raises(
                ValueError, match="cannot perform independent validation"
            ):
                predict.check_design(exported[1], involved, "independent")
        val_c2 = predict.check_design(exported[1], "protenix1", "independent")[4]
        assert val_c2["role"] == "independent"
        assert val_c2["involved_models"] == ["boltz2", "opendde", "chai1"]
    else:
        # Cycle 1 had no selected winner (rg=25 > 18.5), so opendde must not pollute Cycle 2
        assert len(accepted) == 1
        assert accepted[0]["cycle"] == 2
        assert accepted[0]["scoring_model"] == "chai1"
        assert accepted[0]["involved_models"] == ["boltz2", "chai1"]
        val_c2 = predict.check_design(exported[0], "opendde", "independent")[4]
        assert val_c2["role"] == "independent"
        assert val_c2["involved_models"] == ["boltz2", "chai1"]
        with pytest.raises(ValueError, match="cannot perform independent validation"):
            predict.check_design(exported[0], "chai1", "independent")


def test_legacy_configuration_without_involved_models_remains_compatible(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "design"
    for name in ("prediction_input.json", "generated.fasta"):
        copyfile(fixture / name, tmp_path / name)
    base_cfg = json.loads((fixture / "configuration.json").read_text())
    legacy = {
        "recipe": {"model": "boltz2"},
        "target_components_unchanged_sha256": base_cfg[
            "target_components_unchanged_sha256"
        ],
    }
    (tmp_path / "configuration.json").write_text(json.dumps(legacy))
    assert predict.involved_models(legacy) == ["boltz2"]

    val = predict.check_design(tmp_path, "opendde", "independent")[4]
    assert val["role"] == "independent"
    assert val["involved_models"] == ["boltz2"]

    # Legacy assessment_model field is also recognized as involved
    legacy_assessed = {**legacy, "assessment_model": "opendde"}
    (tmp_path / "configuration.json").write_text(json.dumps(legacy_assessed))
    assert predict.involved_models(legacy_assessed) == ["boltz2", "opendde"]
    with pytest.raises(ValueError, match="cannot perform independent validation"):
        predict.check_design(tmp_path, "opendde", "independent")

    # Whitespace-only origin and malformed involved_models must fail closed
    (tmp_path / "configuration.json").write_text(json.dumps({**legacy, "model": "   "}))
    with pytest.raises(ValueError, match="must identify its originating model"):
        predict.check_design(tmp_path, "opendde", "independent")

    for bad in ({"bad": 1}, "opendde", ["boltz2", "   "], ["boltz2", 123]):
        (tmp_path / "configuration.json").write_text(
            json.dumps({**legacy, "involved_models": bad})
        )
        with pytest.raises(ValueError, match="involved_models"):
            predict.check_design(tmp_path, "opendde", "independent")

    # Padded string names are normalized cleanly
    (tmp_path / "configuration.json").write_text(
        json.dumps(
            {
                **legacy,
                "model": " boltz2 ",
                "involved_models": [" boltz2 ", " opendde "],
            }
        )
    )
    assert predict.check_design(tmp_path, "opendde", "auto")[4]["role"] == "self"


def test_predict_target_msa_modes_and_offline_guards(tmp_path):
    from proteinhunters.msa import MSASearch

    job = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACDE",
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": "EFGH",
                    "unpairedMsa": ">q\nEFGH\n>h1\nEFGH\n",
                    "pairedMsa": ">p\nEFGH\n",
                    "unpairedMsaPath": "target.a3m",
                    "templates": [],
                }
            },
        ]
    }
    saved_job, saved_info = predict.prepare_target_msa_validation(
        job, Namespace(msa_mode="saved"), tmp_path
    )
    assert saved_job == job
    assert saved_info == {"target_msa_mode": "saved"}

    single_job, single_info = predict.prepare_target_msa_validation(
        job, Namespace(msa_mode="single"), tmp_path
    )
    assert single_info == {"target_msa_mode": "single"}
    assert single_job["sequences"][1]["protein"]["unpairedMsa"] == ""
    assert single_job["sequences"][1]["protein"]["pairedMsa"] == ""
    assert "unpairedMsaPath" not in single_job["sequences"][1]["protein"]
    assert job["sequences"][1]["protein"]["unpairedMsa"] == ">q\nEFGH\n>h1\nEFGH\n"

    # Populate MSA cache and verify cache-only lookup fills missing target MSA without network
    cache = tmp_path / "msa-cache"
    search = MSASearch(None, cache=cache, allow_remote=False)
    identity = search.identity("EFGH")
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    a3m = ">q\nEFGH\n>hit\nEFGH\n"
    entry_path = cache / key[:2] / f"{key}.json"
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    entry_path.write_text(
        json.dumps(
            {
                "identity": identity,
                "a3m": a3m,
                "sha256": hashlib.sha256(a3m.encode()).hexdigest(),
            }
        )
    )
    bare_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE", "unpairedMsa": ""}},
            {"protein": {"id": "B", "sequence": "EFGH", "unpairedMsa": ""}},
        ]
    }
    args = Namespace(
        msa_mode="cache-only",
        offline=True,
        msa_search_binary=None,
        msa_cache=cache,
        msa_server="https://api.colabfold.com",
        msa_database_id="colabfold-current",
        msa_timeout=60.0,
        msa_refresh=False,
    )
    cached_job, cached_info = predict.prepare_target_msa_validation(
        bare_job, args, tmp_path / "run1"
    )
    assert cached_job["sequences"][1]["protein"]["unpairedMsa"] == a3m
    assert cached_job["sequences"][0]["protein"]["unpairedMsa"] == ""
    assert cached_info["target_msa_mode"] == "cache-only"
    assert cached_info["target_msas"][0]["cache_hit"] is True

    # Cache miss in cache-only mode fails closed
    miss_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "ACDE", "unpairedMsa": ""}},
            {
                "protein": {
                    "id": "B",
                    "sequence": "WXYZ".replace("Z", "A"),
                    "unpairedMsa": "",
                }
            },
        ]
    }
    with pytest.raises(RuntimeError, match="Offline/cache-only MSA mode"):
        predict.prepare_target_msa_validation(miss_job, args, tmp_path / "run2")

    # Contradictory CLI flags fail closed
    with pytest.raises(ValueError, match="cannot be combined with --msa-mode search"):
        predict.validate_msa_options(
            Namespace(msa_mode="search", offline=True, msa_refresh=False)
        )
    with pytest.raises(
        ValueError, match="cannot be combined with --msa-mode cache-only"
    ):
        predict.validate_msa_options(
            Namespace(msa_mode="cache-only", offline=False, msa_refresh=True)
        )
    with pytest.raises(ValueError, match="requires --msa-mode auto or search"):
        predict.validate_msa_options(
            Namespace(msa_mode="saved", offline=False, msa_refresh=True)
        )
