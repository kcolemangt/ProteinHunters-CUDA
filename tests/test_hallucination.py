import json

import numpy as np
import pytest

from proteinhunters import hallucination as h


def stub_features(job, output, **kwargs):
    output.mkdir()
    (output / "model.bin").write_bytes(np.array([1, 1, 0], dtype="<i4").tobytes())
    (output / "model.idx").write_text("m batch.tokens 3\ni batch.designMask 0 3\n")
    return output, {"fixture": True}


def test_zero_steps_is_distribution_argmax_without_gradient_worker(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(h, "prepare_protein_design", stub_features)

    def forbidden(*a, **k):
        raise AssertionError("Gradient worker started for zero-step control")

    monkeypatch.setattr(h, "GradientSession", forbidden)
    seq, record = h.hallucinate(
        b"{}",
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        seed=7,
        steps=0,
    )
    p = h.design_distribution([True, True, False], seed=7)
    assert seq == "".join(h.AA20[i] for i in p[:2].argmax(-1))
    assert record["status"] == "completed" and record["result"]["history"] == []
    assert not (tmp_path / "run/parameters.npy").exists()


def test_preparation_failure_never_falls_back_to_seed(tmp_path, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("missing feature evidence")

    monkeypatch.setattr(h, "prepare_protein_design", fail)
    with pytest.raises(RuntimeError, match="missing feature"):
        h.hallucinate(
            b"{}",
            tmp_path / "run",
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            seed=7,
        )
    record = json.loads((tmp_path / "run/optimization.json").read_text())
    assert record["status"] == "failed"
    assert not (tmp_path / "run/generated.fasta").exists()


def test_zero_step_control_restores_protected_cysteine(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "prepare_protein_design", stub_features)
    seq, record = h.hallucinate(
        b"{}",
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        seed=7,
        steps=0,
        fixed_positions={0: "C"},
    )
    assert seq[0] == "C" and record["fixed_positions"] == {0: "C"}


def test_a_model_without_verified_gradients_is_refused(tmp_path):
    "Validate and process the requested operation."
    import pytest

    from proteinhunters.hallucination import hallucinate

    with pytest.raises(ValueError, match="no verified gradients"):
        hallucinate(
            b"{}",
            tmp_path / "out",
            featurizer="f",
            gradient_binary="g",
            weights_root=tmp_path,
            model="bioemu2",
            seed=1,
            steps=1,
            learning_rate=0.1,
            initialization="uniform",
            scale=2.0,
            optimizer="sgd",
        )


def test_a_language_model_tower_must_be_supplied_not_skipped(tmp_path):
    """chai-1's target_feat is part ESM2 3B, published as its own af3am-esm2 bundle.

    Nothing passed it to the worker, which defaults to a bare relative path; the tower
    would then fail to load - or, worse for a model that fell back, run without it and
    still report chai1. Refuse on the missing blob instead.
    """
    import pytest

    from proteinhunters.hallucination import hallucinate

    (tmp_path / "af3am-chai1").mkdir()
    with pytest.raises(FileNotFoundError, match="af3am-esm2"):
        hallucinate(
            b"{}",
            tmp_path / "out",
            featurizer="f",
            gradient_binary="g",
            weights_root=tmp_path,
            model="chai1",
            seed=1,
            steps=1,
            learning_rate=0.1,
            initialization="uniform",
            scale=2.0,
            optimizer="sgd",
        )


@pytest.mark.parametrize("interval,expected", [(None, [1]), (0, []), (99, [4])])
@pytest.mark.parametrize("resident", [False, True, "restart"])
def test_ef2_refreshes_current_sequence_and_preserves_target(
    tmp_path, monkeypatch, interval, expected, resident
):
    from proteinhunters import model_catalog
    from proteinhunters.design_features import FeatureArchive

    monkeypatch.setattr(model_catalog, "local_dependencies", lambda *args: [])
    prepared_jobs = []
    sessions = []
    source = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "AA"}},
            {"protein": {"id": "B", "sequence": "D", "unpairedMsa": ">q\nD\n"}},
        ]
    }

    def prepare(job, output, **kwargs):
        assert kwargs["model"] == "esmfold2" and "fold_bundle" in kwargs
        prepared_jobs.append(json.loads(job))
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", 3),
            "design_mask": ("i", np.array([1, 1, 0], dtype="<i4")),
        }
        archive.write(output)
        return output, {"native_fixture": True}

    class Session:
        supports_feature_refresh = bool(resident)

        def __init__(self, *args, **kwargs):
            assert kwargs["bf16"] and kwargs["msa_mode"] == "detached"
            self.closed = False
            self.calls = 0
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def refresh_features(self, features):
            assert not self.closed
            return resident is True

        def evaluate(self, pseudo, gradient=True):
            assert not self.closed
            self.calls += 1
            derivative = np.broadcast_to(
                np.arange(20, dtype=np.float32), pseudo.shape
            ).copy()
            return float((pseudo * derivative).sum()), derivative if gradient else None

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    sequence, record = h.hallucinate(
        json.dumps(source).encode(),
        tmp_path / "run",
        featurizer="native",
        gradient_binary="native",
        weights_root=tmp_path,
        model="esmfold2",
        seed=7,
        steps=5,
        fixed_positions={0: "C"},
        refresh_features_every=interval,
    )
    assert sequence[0] == "C"
    assert [entry["before_step"] for entry in record["feature_refreshes"]] == expected
    assert len(prepared_jobs) == len(expected) + 1
    assert all(job["sequences"][1:] == source["sequences"][1:] for job in prepared_jobs)
    assert [
        job["sequences"][0]["protein"]["sequence"] for job in prepared_jobs[1:]
    ] == [entry["sequence"] for entry in record["feature_refreshes"]]
    assert all(entry["sequence"][0] == "C" for entry in record["feature_refreshes"])
    assert all(session.closed for session in sessions)
    assert record["language_model_gradient"] is False
    assert sum(session.calls for session in sessions) == 7
    if interval is None:
        assert len(sessions) == (1 if resident is True else 2)
        assert record["feature_refreshes"][0]["worker_policy"] == (
            "resident" if resident is True else "restart"
        )
        assert [entry["before_step"] for entry in record["feature_refresh_skips"]] == [
            2,
            3,
            4,
        ]


@pytest.mark.parametrize("interval", [-1, 1.5, True])
def test_invalid_refresh_interval_is_refused(tmp_path, interval):
    with pytest.raises(ValueError, match="nonnegative integer"):
        h.hallucinate(
            b"{}",
            tmp_path / "run",
            featurizer="native",
            gradient_binary="native",
            weights_root=tmp_path,
            seed=7,
            refresh_features_every=interval,
        )
    assert not (tmp_path / "run").exists()


def test_refresh_failure_never_exports_a_fallback_sequence(tmp_path, monkeypatch):
    from proteinhunters import model_catalog

    monkeypatch.setattr(model_catalog, "local_dependencies", lambda *args: [])
    prepared = []
    workers = []

    def prepare(job, output, **kwargs):
        if prepared:
            raise RuntimeError("native refresh failed")
        prepared.append(True)
        return stub_features(job, output, **kwargs)

    class Session:
        def __init__(self, *args, **kwargs):
            self.closed = False
            workers.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def evaluate(self, pseudo, gradient=True):
            return 1.0, np.broadcast_to(np.arange(20, dtype=np.float32), pseudo.shape)

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    source = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "AA"}},
            {"protein": {"id": "B", "sequence": "D"}},
        ]
    }
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="native refresh failed"):
        h.hallucinate(
            json.dumps(source).encode(),
            output,
            featurizer="native",
            gradient_binary="native",
            weights_root=tmp_path,
            seed=7,
            steps=3,
            refresh_features_every=1,
        )
    assert all(worker.closed for worker in workers)
    assert not (output / "generated.fasta").exists()
    assert json.loads((output / "optimization.json").read_text())["status"] == "failed"


def _archive(tokens):
    import numpy as np

    from proteinhunters.design_features import FeatureArchive

    archive = FeatureArchive.__new__(FeatureArchive)
    archive.source_hashes = {}
    archive.entries = {
        "batch.tokens": ("m", tokens),
        "batch.sequences": ("m", 1),
        "batch.numMsa": ("m", 1),
        "batch.msaPacked": ("i", np.zeros(tokens, dtype="<i4")),
        "batch.deletionMean": ("t", np.zeros(tokens, dtype="<f4")),
    }
    return archive


def test_an_empty_target_mask_is_allowed_because_the_apo_job_has_no_target(tmp_path):
    """The apo featurisation is the binder with its target removed."""
    import numpy as np

    from proteinhunters.design_features import prepare_design_features

    record = prepare_design_features(
        _archive(4),
        tmp_path / "apo",
        design_mask=np.ones(4, bool),
        target_mask=np.zeros(4, bool),
        msa_rows=1,
    )
    assert record["design_tokens"] == 4 and record["target_tokens"] == 0


def test_a_featurisation_with_nothing_designed_is_still_refused(tmp_path):
    import numpy as np

    from proteinhunters.design_features import prepare_design_features

    with pytest.raises(ValueError, match="Nonempty"):
        prepare_design_features(
            _archive(4),
            tmp_path / "none",
            design_mask=np.zeros(4, bool),
            target_mask=np.ones(4, bool),
            msa_rows=1,
        )


def test_w_apo_is_recorded_and_validated():
    import inspect

    from proteinhunters import hallucination

    signature = inspect.signature(hallucination.hallucinate)
    assert signature.parameters["w_apo"].default == 0.0, "the apo term must be opt-in"


def test_serial_target_contexts_bound_resident_workers_and_refresh_features(tmp_path):
    active = []
    observed = []

    class Worker:
        def __init__(self, features, directory):
            self.features = features

        def __enter__(self):
            active.append(self)
            assert len(active) == 1
            return self

        def evaluate(self, pseudo, **kwargs):
            observed.append((self.features, kwargs["gradient"]))
            return 2.0, pseudo * 3

        def __exit__(self, *args):
            active.remove(self)

    first = h._SerialGradientSession(Worker, "first", tmp_path / "first")
    second = h._SerialGradientSession(Worker, "second", tmp_path / "second")
    x = np.ones((2, 20))
    for session in (first, second, first):
        loss, gradient = session.evaluate(x, gradient=True)
        assert loss == 2.0 and not active
        np.testing.assert_array_equal(gradient, 3 * x)
    first.refresh_features("updated")
    first.evaluate(x, gradient=False)
    assert observed == [
        ("first", True),
        ("second", True),
        ("first", True),
        ("updated", False),
    ]


def test_serial_target_worker_is_closed_after_evaluation_failure(tmp_path):
    closed = []

    class Worker:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def evaluate(self, *args, **kwargs):
            raise RuntimeError("native evaluation failed")

        def __exit__(self, *args):
            closed.append(True)

    session = h._SerialGradientSession(Worker, "features", tmp_path)
    with pytest.raises(RuntimeError, match="native evaluation failed"):
        session.evaluate(np.ones((2, 20)))
    assert closed == [True]
