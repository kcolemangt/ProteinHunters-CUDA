"""CPU behavior checks for the opt-in ligand visibility schedule."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from proteinhunters import hallucination as h
from proteinhunters.constraints import Requirements
from proteinhunters.design_features import FeatureArchive
from proteinhunters.objectives import TargetPlan

JOB = {
    "sequences": [
        {"protein": {"id": "A", "sequence": "WW"}},
        {"ligand": {"id": "B", "ccdCodes": ["ATP"]}},
    ]
}


@pytest.mark.parametrize("model", sorted(h.GRADIENT_MODELS))
@pytest.mark.parametrize("masked_steps", [0, 1, 3, 8])
@pytest.mark.parametrize("resident", [True, False])
def test_visibility_worker_lifetime_gradients_and_refresh(
    tmp_path,
    monkeypatch,
    model,
    masked_steps,
    resident,
):
    from proteinhunters import model_catalog

    monkeypatch.setattr(model_catalog, "local_dependencies", lambda *args: [])
    ef2 = model in h.EF2_FEATURE
    preparations, sessions, calls, refreshes = [], [], [], []

    def prepare(raw, output, **options):
        job = json.loads(raw)
        tokens = 2 if len(job["sequences"]) == 1 else 3
        preparations.append((job, options))
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens" if ef2 else "batch.tokens": ("m", tokens),
            "design_mask" if ef2 else "batch.designMask": (
                "i",
                np.array([1, 1] + [0] * (tokens - 2), dtype="<i4"),
            ),
        }
        if ef2:
            archive.entries.update(
                {
                    "meta/lm_rows": ("m", tokens + 2),
                    "lm/ids": (
                        "i",
                        np.array(
                            [0, 5, 5, 2] + ([13] if tokens == 3 else []), dtype="<i4"
                        ),
                    ),
                    "lm/token_to_row": (
                        "i",
                        np.array([1, 2] + ([4] if tokens == 3 else []), dtype="<i4"),
                    ),
                }
            )
        archive.write(output)
        return output, {"tokens": tokens}

    class Session:
        supports_feature_refresh = True

        def __init__(self, binary, bundle, features, directory, **options):
            assert all(session.closed for session in sessions)
            self.closed = False
            self.tokens = options["tokens"]
            self.options = options
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def refresh_features(self, features):
            assert not self.closed
            archive = FeatureArchive(features)
            assert archive.metadata("meta/tokens") == self.tokens
            ids = archive.tensor("lm/ids", "i", self.tokens + 2).tolist()
            assert ids[1] == h.EsmcSequenceFeatures.TOKEN_IDS["C"]
            assert ids[0] == 0 and ids[3] == 2
            if self.tokens == 3:
                assert ids[4] == 13
            refreshes.append((self.tokens, ids))
            return resident

        def evaluate(self, pseudo, gradient=True, **options):
            assert not self.closed
            assert len(pseudo) == self.tokens
            calls.append((self.tokens, gradient, options.get("w_inter")))
            if self.tokens == 2:
                assert options["w_inter"] == 0.0
            derivative = np.broadcast_to(np.arange(20, dtype=np.float32), pseudo.shape)
            return float((pseudo * derivative).sum()), derivative if gradient else None

    real_optimize = h.optimize

    def optimize(objective, initial, mask, **options):
        def observed(pseudo, **kwargs):
            loss, gradient = objective(pseudo, **kwargs)
            if sessions[-1].tokens == 2 and gradient is not None:
                np.testing.assert_array_equal(gradient[~mask], 0)
                np.testing.assert_array_equal(
                    gradient[mask], np.tile(np.arange(20), (2, 1))
                )
            return loss, gradient

        return real_optimize(observed, initial, mask, **options)

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    monkeypatch.setattr(h, "optimize", optimize)
    sequence, record = h.hallucinate(
        json.dumps(JOB).encode(),
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        model=model,
        seed=9,
        preparation_seed=7,
        steps=3,
        ligand_masked_steps=masked_steps,
        fixed_positions={0: "C"},
        loss_weights={"w_inter": 4.0},
        recipe={**h.default_recipe(model, job=JOB), "bf16": False},
    )
    expected = [2 if step < masked_steps else 3 for step in range(3)]
    assert [tokens for tokens, gradient, _ in calls if gradient] == expected
    assert [tokens for tokens, gradient, _ in calls if not gradient] == [
        expected[-1]
    ] * 2
    assert all(weight == 4.0 for tokens, _, weight in calls if tokens == 3)
    assert all(session.closed for session in sessions)
    assert sequence[0] == "C"
    assert preparations[0][0] == JOB
    assert len(preparations) == (2 if masked_steps else 1)
    if masked_steps:
        assert preparations[1][0]["sequences"] == [
            {"protein": {"id": "A", "sequence": "CA"}}
        ]
        assert preparations[1][1]["allow_single_chain"] is True
        assert preparations[1][1]["msa_rows"] == 1
        assert [entry["ligand_visible"] for entry in record["result"]["history"]] == [
            value == 3 for value in expected
        ]
    assert {options["seed"] for _, options in preparations} == {7}
    if len(sessions) > 1:
        for key in (
            "model",
            "bf16",
            "tf32",
            "recycles",
            "msa_mode",
            "profile_mode",
            "esm_bundle",
        ):
            assert all(
                session.options[key] == sessions[0].options[key] for session in sessions
            )
    assert record["effective_ligand_masked_steps"] == min(masked_steps, 3)
    assert not record["scientific_parity_qualified"]
    assert [entry[0] for entry in refreshes] == (
        expected + [expected[-1]] * 2 if ef2 else []
    )
    if ef2:
        endpoints = record["endpoint_feature_refreshes"]
        assert [entry["endpoint"] for entry in endpoints] == ["initial", "final"]
        assert endpoints[-1]["sequence"] == sequence
        assert all(
            entry["ligand_visible"] == (expected[-1] == 3) for entry in endpoints
        )
        for (_, ids), entry in zip(refreshes, record["feature_refreshes"] + endpoints):
            assert ids[1:3] == [
                h.EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in entry["sequence"]
            ]
            if masked_steps and "before_step" in entry:
                assert entry["ligand_visible"] == (entry["before_step"] >= masked_steps)


@pytest.mark.parametrize("value", [-1, True, 1.5, None])
def test_invalid_mask_budget_before_resources(tmp_path, value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        h.hallucinate(
            json.dumps(JOB).encode(),
            tmp_path / "out",
            seed=1,
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            ligand_masked_steps=value,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "change,options",
    [
        (
            {
                "sequences": [
                    JOB["sequences"][0],
                    {"protein": {"id": "B", "sequence": "D"}},
                ]
            },
            {},
        ),
        (
            {
                "sequences": [
                    {"protein": {"id": ["A", "C"], "sequence": "WW"}},
                    JOB["sequences"][1],
                ]
            },
            {},
        ),
        ({}, {"w_apo": 0.1}),
        ({}, {"target_plan": TargetPlan(mode="dual")}),
        ({}, {"requirements": Requirements(contacts=(SimpleNamespace(),))}),
        ({"constraints": {"fixture": True}}, {}),
        ({"bondedAtomPairs": [[1, 2]]}, {}),
        ({}, {"refresh_features_every": 1}),
    ],
)
def test_unsupported_masking_before_resources(tmp_path, change, options):
    with pytest.raises(ValueError, match="Ligand masking"):
        h.hallucinate(
            json.dumps({**JOB, **change}).encode(),
            tmp_path / "out",
            seed=1,
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            ligand_masked_steps=1,
            **options,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("budget", [0, 2, 99])
def test_cli_one_design_transports_explicit_mask_budget(tmp_path, monkeypatch, budget):
    from argparse import Namespace

    from proteinhunters.hallucination_recipes import (
        GENERATION_DEFAULTS,
        configure_recipe,
    )
    from proteinhunters.workflows import generate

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
            "--hallucination-ligand-masked-steps",
            str(budget),
        ],
        namespace=Namespace(**dict.fromkeys(GENERATION_DEFAULTS)),
    )
    args.hallucination_recipe_settings = configure_recipe(args, JOB)

    class Observed(Exception):
        pass

    def observe(raw, *args, **kwargs):
        assert kwargs["ligand_masked_steps"] == budget
        assert json.loads(raw)["sequences"][1:] == JOB["sequences"][1:]
        raise Observed

    monkeypatch.setattr(generate, "hallucinate", observe)
    with pytest.raises(Observed):
        generate.one_design(args, JOB, 0, None, SimpleNamespace(environment={}))


@pytest.mark.parametrize(
    "extra",
    [
        ["--hallucination-ligand-masked-steps", "-1"],
        ["--hallucination-ligand-masked-steps", "True"],
        ["--hallucination-ligand-masked-steps", "1", "--hallucination-w-apo", "0.5"],
        ["--hallucination-ligand-masked-steps", "1"],
    ],
)
def test_cli_rejects_before_output_or_workers(tmp_path, monkeypatch, extra):
    from proteinhunters.workflows import generate

    def forbidden(*args, **kwargs):
        raise AssertionError("Worker opened before validation")

    monkeypatch.setattr(generate, "NativeSession", forbidden)
    monkeypatch.setattr(generate, "GradientSession", forbidden, raising=False)
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as error:
        generate.main(
            [
                "--workflow",
                "hallucination",
                "--model",
                "boltz2",
                "--target-seq",
                "DDD",
                "--binder-length",
                "2",
                "--msa-mode",
                "single",
                "--output",
                str(output),
                *extra,
            ]
        )
    assert error.value.code == 2
    assert not output.exists()


def test_ef2_masking_rejects_disabled_esmc_refresh_before_resources(tmp_path):
    with pytest.raises(ValueError, match="unqualified"):
        h.hallucinate(
            json.dumps(JOB).encode(),
            tmp_path / "out",
            seed=1,
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            model="esmfold2",
            ligand_masked_steps=1,
            refresh_features_every=0,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("budget", [-1, True, 1.5, None])
def test_invalid_mask_budget_precedes_reading_job(tmp_path, budget):
    with pytest.raises(ValueError, match="ligand_masked_steps"):
        h.hallucinate(
            tmp_path / "missing-input.json",
            tmp_path / "out",
            seed=1,
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            ligand_masked_steps=budget,
        )
    assert not (tmp_path / "out").exists()
