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
