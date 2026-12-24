import json
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.optimization import optimize

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "case", json.loads((FIXTURES / "optimizer.json").read_text())["cases"]
)
def test_frozen_reference_optimizer(case):
    with np.load(FIXTURES / (case["key"] + ".npz")) as f:
        initial, target, mask, expected = (
            f[k] for k in ("initial", "target", "mask", "expected")
        )

    def objective(x, gradient=True):
        difference = x - target
        return float(
            np.sum(difference * difference) / 2
        ), difference if gradient else None

    result = optimize(objective, initial, mask, **case["args"])
    np.testing.assert_allclose(result["parameters"], expected, atol=3e-5, rtol=3e-5)
    assert len(result["sequence"]) == mask.sum()
    assert "C" not in result["sequence"]
    assert len(result["history"]) == case["args"]["steps"]
    assert (
        result["loss_delta"]
        == result["final_loss_at_final_schedule"]
        - result["initial_loss_at_final_schedule"]
    )


def test_dead_gradient_is_not_a_successful_design():
    def dead(x, gradient=True):
        return 1.0, np.zeros_like(x) if gradient else None

    with pytest.raises(FloatingPointError, match="dead"):
        optimize(
            dead,
            np.ones((2, 20), np.float32) / 20,
            [True, False],
            steps=3,
            learning_rate=0.2,
            schedule="boltzdesign",
        )


@pytest.mark.parametrize("schedule", ["boltzdesign", "boltzdesign_ppi"])
@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_fixed_identities_reach_every_objective_call(schedule, optimizer):
    from proteinhunters.initialization import AA20, design_distribution

    mask = np.array([False, True, True, False, True])
    initial = design_distribution(mask, seed=7)
    fixed = np.eye(20, dtype=np.float32)[AA20.index("C")]
    seen = []

    def objective(x, gradient=True):

        np.testing.assert_array_equal(x[2], fixed)
        seen.append(gradient)
        target = np.eye(20, dtype=np.float32)[AA20.index("G")]
        delta = x - target
        return float(np.sum(delta * delta) / 2), delta if gradient else None

    result = optimize(
        objective,
        initial,
        mask,
        steps=10,
        learning_rate=0.2,
        schedule=schedule,
        optimizer=optimizer,
        normalize=True,
        omit="C",
        entropy_weight=0.1,
        fixed_positions={1: "C"},
    )
    assert result["sequence"][1] == "C"
    assert len(seen) == 12 and seen[-2:] == [False, False]


@pytest.mark.parametrize(
    "fixed", [{3: "A"}, {-1: "A"}, {True: "A"}, {1: "AA"}, {1: "X"}, {0: "A", 1: "C"}]
)
def test_invalid_or_fully_fixed_design_rejected(fixed):
    with pytest.raises(
        ValueError,
        match=r"At least one unfixed design position required|Fixed identity must be a canonical amino acid|Fixed position outside binder",
    ):
        optimize(
            None,
            np.ones((2, 20), np.float32) / 20,
            [True, True],
            steps=3,
            learning_rate=0.2,
            schedule="boltzdesign",
            fixed_positions=fixed,
        )


def quadratic_objective(values, gradient=True):
    target = np.eye(20, dtype=np.float32)[0]
    difference = values - target
    return float(np.sum(difference * difference) / 2), difference if gradient else None


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
@pytest.mark.parametrize("budget,soft_steps", [(125, 75), (50, 31)])
def test_soft_stage_learning_rate_reaches_both_endpoints(optimizer, budget, soft_steps):
    result = optimize(
        quadratic_objective,
        np.zeros((2, 20), np.float32),
        [True, True],
        steps=budget,
        learning_rate=0.1,
        soft_start_lr=0.2,
        schedule="boltzdesign_ppi",
        optimizer=optimizer,
        normalize=True,
    )
    history = result["history"]
    rates = [row["learning_rate"] for row in history]
    np.testing.assert_allclose(
        rates[:soft_steps], np.linspace(0.2, 0.1, soft_steps), rtol=1e-7
    )
    assert rates[soft_steps] == pytest.approx(0.1)
    assert rates[-1] == pytest.approx(0.001)
    assert [row["step"] for row in history if row["rescaled_logits"]] == [soft_steps]


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_a_constant_soft_start_preserves_the_existing_trajectory(optimizer):
    options = {
        "steps": 50,
        "learning_rate": 0.1,
        "schedule": "boltzdesign_ppi",
        "optimizer": optimizer,
        "normalize": True,
    }
    initial = np.zeros((2, 20), np.float32)
    original = optimize(quadratic_objective, initial, [True, True], **options)
    constant = optimize(
        quadratic_objective, initial, [True, True], soft_start_lr=0.1, **options
    )
    np.testing.assert_array_equal(original["parameters"], constant["parameters"])


@pytest.mark.parametrize("rate", [0.0, -0.1, float("nan"), float("inf"), True])
def test_invalid_soft_start_rates_fail_before_objective_calls(rate):
    with pytest.raises(ValueError, match="soft_start_lr"):
        optimize(
            None,
            np.zeros((2, 20), np.float32),
            [True, True],
            steps=50,
            learning_rate=0.1,
            soft_start_lr=rate,
            schedule="boltzdesign_ppi",
        )


def test_endpoint_refresh_matches_each_query_without_changing_updates():
    from proteinhunters.initialization import AA20

    initial = np.zeros((2, 20), dtype=np.float32)
    initial[:, AA20.index("A")] = 0.1
    mask = np.ones(2, dtype=bool)
    state = {"sequence": None}
    observed = []
    endpoints = []
    evaluations = []

    def observe(step, sequence):
        observed.append((step, sequence))
        state["sequence"] = sequence

    def endpoint(label, sequence):
        endpoints.append((label, sequence))
        state["sequence"] = sequence

    def objective(pseudo, gradient=True):
        sequence = "".join(AA20[i] for i in pseudo.argmax(-1))
        evaluations.append((gradient, sequence, state["sequence"]))
        derivative = np.zeros_like(pseudo)
        derivative[:, AA20.index("A")] = 1
        derivative[:, AA20.index("R")] = -1
        return float((pseudo * derivative).sum()), derivative if gradient else None

    options = {
        "steps": 3,
        "learning_rate": 100.0,
        "schedule": "boltzdesign_ppi",
        "optimizer": "sgd",
        "fixed_positions": {0: "C"},
        "before_step": observe,
    }
    baseline = optimize(objective, initial, mask, **options)
    baseline_observed = observed.copy()
    observed.clear()
    evaluations.clear()
    actual = optimize(objective, initial, mask, before_endpoint=endpoint, **options)
    assert endpoints == [("initial", "CA"), ("final", actual["sequence"])]
    assert actual["sequence"] != "CA"
    assert evaluations[-2:] == [
        (False, "CA", "CA"),
        (False, actual["sequence"], actual["sequence"]),
    ]
    assert observed == baseline_observed
    assert state["sequence"] == actual["sequence"]
    np.testing.assert_array_equal(actual["parameters"], baseline["parameters"])
    assert [
        {k: v for k, v in entry.items() if k != "seconds"}
        for entry in actual["history"]
    ] == [
        {k: v for k, v in entry.items() if k != "seconds"}
        for entry in baseline["history"]
    ]
