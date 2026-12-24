"""GPU regressions for recycled design evaluations on the synthetic fixture."""

import os
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.design_features import FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import GradientSession, design_bin_centers
from proteinhunters.layout import defaults


@pytest.fixture(scope="module")
def recycled_design_fixture(tmp_path_factory):
    gpu = os.environ.get("PH_TEST_RECYCLE_GPU")
    if not gpu:
        pytest.skip("Set PH_TEST_RECYCLE_GPU to a CUDA GPU index or UUID")

    root = Path(__file__).resolve().parents[1]
    paths = defaults("boltz2")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    features, _ = prepare_protein_design(
        (root / "examples/design/prediction_input.json").read_bytes(),
        tmp_path_factory.mktemp("recycled-design") / "preparation",
        binary=paths["featurizer"],
        model="boltz2",
        seed=7,
        msa_rows=1024,
        environment=environment,
    )
    archive = FeatureArchive(features)
    tokens = archive.metadata("batch.tokens")
    mask = archive.tensor("batch.designMask", "i", tokens).astype(bool)
    binary = os.environ.get("PH_TEST_RECYCLE_BINARY", paths["gradient_binary"])

    def worker(output, *, recycles, cuda_graph=True, bf16=False):
        return GradientSession(
            binary,
            paths["weights_root"] / "af3am-boltz2",
            features,
            output,
            tokens=tokens,
            model="boltz2",
            bin_centers=design_bin_centers("boltz2"),
            msa_mode="boltzdesign",
            profile_mode="mean",
            recycles=recycles,
            cuda_graph=cuda_graph,
            bf16=bf16,
            environment=environment,
        )

    return worker, mask


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_recycled_loss_is_independent_of_previous_calls(
    recycled_design_fixture, tmp_path, cuda_graph
):
    worker, mask = recycled_design_fixture
    sequence = np.zeros((len(mask), 20), np.float32)
    sequence[mask, 1] = 1
    other = np.zeros_like(sequence)
    other[mask, 2] = 1
    with worker(
        tmp_path / "worker", recycles=1, cuda_graph=cuda_graph, bf16=True
    ) as design:
        reference, _ = design.evaluate(sequence)
        reference_other, _ = design.evaluate(other)
        assert abs(reference - reference_other) > 1e-4
        for query, expected in (
            (sequence, reference),
            (sequence, reference),
            (other, reference_other),
            (sequence, reference),
        ):
            loss, _ = design.evaluate(query, gradient=False)
            assert loss == pytest.approx(expected, abs=1e-5)
        loss, _ = design.evaluate(sequence)
        assert loss == pytest.approx(reference, abs=1e-5)


@pytest.mark.parametrize("recycles", [2, 3])
def test_recycled_gradient_matches_finite_differences(
    recycled_design_fixture, tmp_path, recycles
):
    worker, mask = recycled_design_fixture
    rng = np.random.default_rng(4)
    sequence = np.zeros((len(mask), 20), np.float32)
    sequence[mask] = rng.uniform(0.03, 0.10, (mask.sum(), 20))
    direction = np.zeros_like(sequence)
    direction[mask] = rng.normal(size=(mask.sum(), 20))
    direction /= np.linalg.norm(direction)
    with worker(tmp_path / "worker", recycles=recycles) as design:
        _, gradient = design.evaluate(sequence)
        derivative = float(np.sum(gradient * direction))
        for step in (0.008, 0.004):
            plus, _ = design.evaluate(sequence + step * direction, gradient=False)
            minus, _ = design.evaluate(sequence - step * direction, gradient=False)
            finite_difference = (plus - minus) / (2 * step)
            assert derivative == pytest.approx(finite_difference, rel=0.03, abs=5e-4)
        _, repeated_gradient = design.evaluate(sequence)
        np.testing.assert_allclose(repeated_gradient, gradient, atol=1e-5)
