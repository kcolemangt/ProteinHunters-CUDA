"""Opt-in checks for binder query/profile semantics on native GPU workers."""

import os
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.design_features import FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    GradientSession,
    design_bin_centers,
)
from proteinhunters.layout import defaults
from proteinhunters.model_catalog import local_dependencies


@pytest.fixture(
    scope="module",
    params=["openbind0", "boltz2", "chai1", "esmfold2", "esmfold2_fast"],
)
def conditioning_fixture(request, tmp_path_factory):
    gpu = os.environ.get("PH_TEST_CONDITIONING_GPU")
    if not gpu:
        pytest.skip("Set PH_TEST_CONDITIONING_GPU to a free CUDA GPU index or UUID")
    model = request.param
    root = Path(__file__).resolve().parents[1]
    paths = defaults(model)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    fold_bundle = paths["weights_root"] / ("af3am-" + GRADIENT_MODELS[model])
    ef2 = model in EF2_FEATURE
    features, _ = prepare_protein_design(
        (root / "examples/design/prediction_input.json").read_bytes(),
        tmp_path_factory.mktemp("conditioning-" + model) / "preparation",
        binary=paths["featurizer"],
        model=model,
        seed=7,
        msa_rows=32,
        environment=environment,
        **({"fold_bundle": fold_bundle} if ef2 else {}),
    )
    archive = FeatureArchive(features)
    tokens = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
    mask = archive.tensor(
        "design_mask" if ef2 else "batch.designMask", "i", tokens
    ).astype(bool)
    if not ef2:
        # Give the frozen profile a known nonzero value so dropping it is observable,
        # including when the featurizer's single-sequence profile is otherwise empty.
        profile = archive.tensor("batch.profile", "t", tokens * 31).reshape(tokens, 31)
        profile[mask] = 0
        profile[mask, 7] = 1
        features = Path(features).parent / "conditioning-features"
        archive.write(features)
    sequence = np.zeros((tokens, 20), dtype=np.float32)
    sequence[mask] = 0.02
    sequence[mask, 1] = 0.62
    dependencies = local_dependencies(paths["weights_root"], model)
    override = (
        "PH_TEST_CONDITIONING_EF2_BINARY" if ef2 else "PH_TEST_CONDITIONING_BINARY"
    )
    binary = os.environ.get(override, paths["gradient_binary"])

    def worker(output, msa_mode, profile_mode, *, bf16=False, cuda_graph=False):
        return GradientSession(
            binary,
            fold_bundle,
            features,
            output,
            tokens=tokens,
            model=model,
            msa_mode=msa_mode,
            profile_mode=profile_mode,
            bin_centers=design_bin_centers(model),
            esm_bundle=dependencies[0][1].parent if dependencies else None,
            cuda_graph=cuda_graph,
            bf16=bf16,
            environment=environment,
        )

    return model, worker, mask, sequence


def test_profile_detachment_preserves_forward_values(conditioning_fixture, tmp_path):
    model, worker, mask, sequence = conditioning_fixture
    query = "detached" if model == "esmfold2_fast" else "query_grad"
    losses = []
    for profile in ("position", "position_grad"):
        with worker(tmp_path / profile, query, profile) as session:
            loss, gradient = session.evaluate(sequence)
            losses.append(loss)
            assert np.isfinite(gradient).all()
            assert np.all(gradient[~mask] == 0)
    assert losses[0] == pytest.approx(losses[1], abs=1e-5)


def test_integer_mean_applies_a_zero_profile_for_fractional_queries(
    conditioning_fixture, tmp_path
):
    model, worker, _, sequence = conditioning_fixture
    if model in EF2_FEATURE:
        pytest.skip("Integer-query conditioning is not an ESMFold2 mode")
    losses = {}
    for profile in ("frozen", "mean", "zero"):
        with worker(tmp_path / profile, "integer_query", profile) as session:
            losses[profile], _ = session.evaluate(sequence)
    assert losses["mean"] == pytest.approx(losses["zero"], abs=1e-5)
    assert abs(losses["zero"] - losses["frozen"]) > 1e-6


def test_top_amino_acid_surrogate_preserves_forward_values(
    conditioning_fixture, tmp_path
):
    model, worker, _, sequence = conditioning_fixture
    query = "detached" if model == "esmfold2_fast" else "query_grad"
    losses = []
    for profile in ("argmax", "argmax_grad"):
        with worker(tmp_path / profile, query, profile) as session:
            loss, _ = session.evaluate(sequence)
            losses.append(loss)
    assert losses[0] == pytest.approx(losses[1], abs=1e-5)


def test_local_gradient_with_a_fixed_top_amino_acid_profile(
    conditioning_fixture, tmp_path
):
    model, worker, mask, sequence = conditioning_fixture
    query = "detached" if model == "esmfold2_fast" else "query_grad"
    direction = np.zeros_like(sequence)
    rng = np.random.default_rng(1781)
    values = rng.normal(size=(mask.sum(), 20)).astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    direction[mask] = values
    direction /= np.linalg.norm(direction)
    with worker(tmp_path / "derivative", query, "argmax") as session:
        _, gradient = session.evaluate(sequence)
        analytic = float(np.sum(gradient * direction))
        for epsilon in (0.01, 0.005):
            plus, _ = session.evaluate(sequence + epsilon * direction, gradient=False)
            minus, _ = session.evaluate(sequence - epsilon * direction, gradient=False)
            numerical = (plus - minus) / (2 * epsilon)
            assert analytic == pytest.approx(numerical, rel=0.03, abs=5e-4)


@pytest.mark.parametrize("profile", ["position_grad", "argmax_grad"])
def test_bf16_profile_graph_uses_the_current_sequence(
    conditioning_fixture, tmp_path, profile
):
    model, worker, mask, sequence = conditioning_fixture
    if model in EF2_FEATURE:
        pytest.skip("CUDA graphs are not integrated in the ESMFold2 design worker")
    other = np.roll(sequence, 5, axis=1)
    with worker(
        tmp_path / "graph", "query_grad", profile, bf16=True, cuda_graph=True
    ) as session:
        reference, _ = session.evaluate(sequence)
        changed, gradient = session.evaluate(other)
        assert abs(reference - changed) > 1e-4
        assert np.isfinite(gradient).all()
        assert np.all(gradient[~mask] == 0)
        restored, _ = session.evaluate(sequence)
        assert restored == pytest.approx(reference, rel=1e-4, abs=5e-4)
