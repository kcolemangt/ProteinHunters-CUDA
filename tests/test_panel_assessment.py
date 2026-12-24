import copy
import json
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from proteinhunters.hallucination_recipes import GENERATION_DEFAULTS, configure_recipe
from proteinhunters.metrics import post_mpnn_passes
from proteinhunters.workflows import generate


@pytest.mark.parametrize("model", ["esmfold2", "esmfold2_fast", "boltz2"])
@pytest.mark.parametrize("preset", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_cli_constructs_prediction_workers_with_matching_precision(
    tmp_path, monkeypatch, model, preset, exact
):
    workers = []

    class StopBeforeStartup(Exception):
        pass

    def native(binary, weights_root, name, **kwargs):
        workers.append((name, Path(binary).name, kwargs["exact"]))
        return SimpleNamespace(close=lambda: None)

    def stop(*args, **kwargs):
        raise StopBeforeStartup

    monkeypatch.setattr(generate, "NativeSession", native)
    monkeypatch.setattr(generate, "MpnnSession", stop)
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "GPU-fixture"
    )
    argv = [
        "--model",
        model,
        "--workflow",
        "hallucination",
        "--target-seq",
        "EFG",
        "--binder-length",
        "3",
        "--output",
        str(tmp_path / "run"),
        "--binary",
        str(tmp_path / ("cf-ef2" if model.startswith("esmfold2") else "cf-af3")),
        "--weights-root",
        str(tmp_path / "weights"),
        "--gradient-binary",
        str(tmp_path / "gradient"),
        "--featurizer",
        str(tmp_path / "featurizer"),
        "--mpnn-python",
        "python",
        "--mpnn-entrypoint",
        str(tmp_path / "mpnn.py"),
        "--cycle-models",
        "opendde",
        "--msa-mode",
        "single",
    ]
    if preset:
        argv += ["--hallucination-recipe", "panel-v1"]
    if exact:
        argv += ["--exact"]
    with pytest.raises(StopBeforeStartup):
        generate.main(argv)
    assert workers == [
        (
            model,
            "cf-ef2" if model.startswith("esmfold2") else "cf-af3",
            exact or (preset and model == "esmfold2"),
        ),
        ("opendde", "cf-af3", exact),
    ]


@pytest.mark.parametrize("index", range(5))
def test_nonfinite_post_mpnn_metric_cannot_pass(index):
    values = [0.7, 0.7, 3.5, 18.49, 18.49]
    assert post_mpnn_passes(*values)
    for nonfinite in [float("nan"), float("inf"), -float("inf")]:
        invalid = list(values)
        invalid[index] = nonfinite
        assert not post_mpnn_passes(*invalid)


@pytest.mark.parametrize("percent_x", [0, 70, 100])
def test_panel_preparation_preserves_fixed_identity_independent_of_percent_x(
    tmp_path, monkeypatch, percent_x
):
    from proteinhunters.constraints import Requirements
    from proteinhunters.objectives import TargetPlan

    args = generate.build_parser().parse_args(
        [
            "--model",
            "boltz2",
            "--workflow",
            "hallucination",
            "--hallucination-recipe",
            "panel-v1",
            "--output",
            str(tmp_path),
        ],
        namespace=Namespace(**dict.fromkeys(GENERATION_DEFAULTS)),
    )
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "GGG"}},
            {"protein": {"id": "B", "sequence": "EFG"}},
        ]
    }
    args.hallucination_recipe_settings = configure_recipe(args, job)
    args.percent_x = percent_x
    args.design_spec = {"requirements": {}, "targets": {}}
    monkeypatch.setattr(
        Requirements, "from_snapshot", lambda *args: SimpleNamespace(fixed={1: "C"})
    )
    monkeypatch.setattr(TargetPlan, "from_snapshot", lambda *args: TargetPlan())

    class ObservedPreparation(Exception):
        pass

    def observe(raw, *args, **kwargs):
        assert json.loads(raw)["sequences"][0]["protein"]["sequence"] == "ACA"
        assert kwargs["fixed_positions"] == {1: "C"}
        raise ObservedPreparation

    monkeypatch.setattr(generate, "hallucinate", observe)
    with pytest.raises(ObservedPreparation):
        generate.one_design(args, job, 0, None, SimpleNamespace(environment={}))


@pytest.mark.parametrize("ligand", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "passing_endpoint",
        "apo_rg_limit",
        "nonfinite",
        "no_apo",
        "explicit_iptm",
        "explicit_alanine",
    ],
)
def test_panel_assesses_both_ranked_sequences_with_common_af3(
    tmp_path, monkeypatch, ligand, case
):
    extra = {
        "no_apo": ["--no-apo-check"],
        "explicit_iptm": ["--high-iptm-threshold", "0.75"],
        "explicit_alanine": ["--max-alanine-percentage", "0.2"],
    }.get(case, [])
    args = generate.build_parser().parse_args(
        [
            "--model",
            "boltz2",
            "--workflow",
            "hallucination",
            "--hallucination-recipe",
            "panel-v1",
            "--seed",
            "9133",
            "--output",
            str(tmp_path),
            *extra,
        ],
        namespace=Namespace(**dict.fromkeys(GENERATION_DEFAULTS)),
    )
    target = (
        {"ligand": {"id": "B", "ccdCodes": ["SAM"]}}
        if ligand
        else {"protein": {"id": "B", "sequence": "EFG", "unpairedMsa": ">q\nEFG\n"}}
    )
    job = {"sequences": [{"protein": {"id": "A", "sequence": "AAA"}}, target]}
    original = copy.deepcopy(job)
    args.hallucination_recipe_settings = configure_recipe(args, job)
    requests, geometry = [], {}

    def hallucinate(raw, output, **kwargs):
        assert kwargs["seed"] == 9133 and kwargs["preparation_seed"] == 7
        assert kwargs["recipe"]["msa_rows"] == (32 if ligand else 1024)
        assert json.loads(raw)["sequences"][1:] == [target]
        assert json.loads(raw)["sequences"][0]["protein"]["sequence"] == "AAA"
        return "AAA", {"seconds": 0.01}

    class Worker:
        def __init__(self, model):
            self.model = model

        def predict(self, raw, output, **kwargs):
            document = json.loads(raw)
            sequence = document["sequences"][0]["protein"]["sequence"]
            apo = len(document["sequences"]) == 1
            requests.append((self.model, sequence, apo, kwargs))
            assert apo or document["sequences"][1:] == [target]
            assert (
                kwargs["seed"],
                kwargs["recycles"],
                kwargs["steps"],
                kwargs["samples"],
            ) == (9133, 3, 200, 1)
            output.mkdir(parents=True)
            path = output / "model.cif"
            path.write_text(
                "Explicit synthetic workflow fixture; no structural accuracy claim"
            )
            rg = 17.0
            if apo:
                if sequence == "ADD":
                    rg = 19.0
                elif case == "apo_rg_limit":
                    rg = 18.5
                elif case == "nonfinite":
                    rg = float("nan")
            geometry[str(path)] = rg
            return {
                "structure": str(path),
                "provenance": {"client_seconds": 0.01},
                "metrics": {
                    "iptm": 0.7 if sequence == "ARR" else 0.9,
                    "plddt": 0.2 if not apo and sequence == "ARR" else 0.9,
                    "binder_plddt": 0.7 if apo and sequence == "ARR" else 0.9,
                    "ipsae": 0.7,
                },
            }

    def redesign(structure, output, **kwargs):
        assert kwargs["seed"] == 111 + 9133
        assert kwargs["candidate_draws"] == 16 and kwargs["samples"] == 2
        assert kwargs["temperature"] == 0.1 and kwargs["omit"] == "C"
        assert kwargs["fixed"] == {0: "A"}
        assert kwargs["model_type"] == ("ligand_mpnn" if ligand else "soluble_mpnn")
        return ["ARR", "ADD"], {"seconds": 0.01, "candidate_draws": 16}

    def interface(path, *, cutoff):
        assert cutoff == 4.0
        assert "initial" in str(path)
        return {0: "A"}

    monkeypatch.setattr(generate, "hallucinate", hallucinate)
    monkeypatch.setattr(generate, "redesign", redesign)
    monkeypatch.setattr(generate, "interface_residues", interface)
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, *args, **kwargs: (result["structure"], result["metrics"]),
    )
    monkeypatch.setattr(
        generate,
        "binder_rg",
        lambda path, sequence: {"rg_angstrom": geometry[str(Path(path))]},
    )
    monkeypatch.setattr(generate, "binder_apo_holo_rmsd", lambda *args: 3.5)
    record, cycles, accepted = generate.one_design(
        args,
        job,
        0,
        {"boltz2": Worker("boltz2"), "opendde": Worker("opendde")},
        SimpleNamespace(environment={}),
    )
    assert job == original
    assert len(requests) == (3 if case == "no_apo" else 5)
    assert requests[0][:3] == ("boltz2", "AAA", False)
    assert all(model == "opendde" for model, _, _, _ in requests[1:])
    assert cycles[0]["scoring_model"] == "opendde"
    assert record["prediction_seed"] == 9133 and record["assessment"] == "post_mpnn"
    assert len(cycles[0]["candidates"]) == 2
    if case == "passing_endpoint":
        assert len(accepted) == 1 and accepted[0]["binder_seq"] == "ARR"
        assert accepted[0]["apo_plddt"] == 0.7 and accepted[0]["apo_rmsd"] == 3.5
        assert accepted[0]["complex_plddt"] == 0.2
        assert accepted[0]["alanine_percentage"] > 0.2
        assert record["best_sequence"] == "ARR"
    else:
        assert accepted == [] and record["best_sequence"] is None
    assert all(c["apo_checked"] for c in cycles[0]["candidates"]) == (case != "no_apo")
