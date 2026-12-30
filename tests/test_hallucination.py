import json

import numpy as np
import pytest

from proteinhunters import hallucination as h


def stub_features(job, output, **kwargs):
    output.mkdir()
    (output / "model.bin").write_bytes(np.array([1, 1, 0], dtype="<i4").tobytes())
    (output / "model.idx").write_text("m batch.tokens 3\ni batch.designMask 0 3\n")
    return output, {"fixture": True}


@pytest.mark.parametrize(
    ("initialization", "scale"), [(None, 0.01), ("gumbel_softmax", 2.0)]
)
def test_zero_steps_is_distribution_argmax_without_gradient_worker(
    tmp_path, monkeypatch, initialization, scale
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
        **({"initialization": initialization} if initialization else {}),
    )
    mode = initialization or "gaussian_logits"
    p = h.design_distribution([True, True, False], seed=7, mode=mode, scale=scale)
    p[:, h.AA20.index("C")] = -np.inf
    assert seq == "".join(h.AA20[i] for i in p[:2].argmax(-1))
    assert (record["initialization"], record["scale"]) == (mode, scale)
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


@pytest.mark.parametrize("preparation_seed", [None, 0, 7])
def test_preparation_seed_is_independent_of_sequence_initialization(
    tmp_path, monkeypatch, preparation_seed
):
    observed = []

    def prepare(job, output, **kwargs):
        observed.append(kwargs["seed"])
        return stub_features(job, output, **kwargs)

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    sequence, record = h.hallucinate(
        b"{}",
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        seed=9133,
        preparation_seed=preparation_seed,
        steps=0,
    )
    expected_seed = 9133 if preparation_seed is None else preparation_seed
    assert observed == [expected_seed]
    assert record["preparation_seed"] == expected_seed
    assert record["feature_seed"] == expected_seed + 1
    initial = h.design_distribution(
        [True, True, False], seed=9133, mode="gaussian_logits", scale=0.01
    )
    initial[:, h.AA20.index("C")] = -np.inf
    assert sequence == "".join(h.AA20[i] for i in initial[:2].argmax(-1))


@pytest.mark.parametrize("seed", [-1, 1.5, True, float("nan")])
def test_invalid_preparation_seed_is_refused_before_preparation(tmp_path, seed):
    with pytest.raises(ValueError, match="preparation_seed"):
        h.hallucinate(
            b"{}",
            tmp_path / "run",
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            seed=9133,
            preparation_seed=seed,
        )
    assert not (tmp_path / "run").exists()


def test_preparation_seed_is_preserved_across_contexts_apo_and_refresh(
    tmp_path, monkeypatch
):
    from proteinhunters.design_features import FeatureArchive
    from proteinhunters.objectives import TargetPlan

    observed = []
    source = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "WW"}},
            {"protein": {"id": "B", "sequence": "D", "unpairedMsa": ">q\nD\n"}},
            {"protein": {"id": "C", "sequence": "E", "unpairedMsa": ">q\nE\n"}},
        ]
    }

    def prepare(job, output, **kwargs):
        document = json.loads(job)
        observed.append((output.relative_to(tmp_path / "run"), kwargs["seed"]))
        assert all(
            entity in source["sequences"][1:] for entity in document["sequences"][1:]
        )
        tokens = 2 + len(document["sequences"]) - 1
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "batch.tokens": ("m", tokens),
            "batch.designMask": (
                "i",
                np.array([1, 1] + [0] * (tokens - 2), dtype="<i4"),
            ),
        }
        archive.write(output)
        return output, {"fixture": True}

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            pass

        def evaluate(self, pseudo, gradient=True, **kwargs):
            derivative = np.broadcast_to(np.arange(20, dtype=np.float32), pseudo.shape)
            return float((pseudo * derivative).sum()), derivative if gradient else None

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    monkeypatch.setattr(TargetPlan, "distance_groups", lambda *args, **kwargs: [])
    _, record = h.hallucinate(
        json.dumps(source).encode(),
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        seed=9133,
        preparation_seed=7,
        steps=3,
        target_plan=TargetPlan.build(source, mode="dual"),
        w_apo=0.5,
        refresh_features_every=1,
    )
    assert len(observed) >= 6
    assert {seed for _, seed in observed} == {7}
    assert any(str(path).startswith("target-2/refresh/") for path, _ in observed)
    assert any(
        str(path).startswith("refresh/") and "/apo/" in str(path)
        for path, _ in observed
    )
    assert record["seed"] == 9133 and record["preparation_seed"] == 7


@pytest.mark.parametrize("rate", [0.0, -0.1, float("nan"), float("inf"), True])
def test_invalid_soft_start_rate_is_refused_before_preparation(tmp_path, rate):
    with pytest.raises(ValueError, match="soft_start_lr"):
        h.hallucinate(
            b"{}",
            tmp_path / "run",
            featurizer="stub",
            gradient_binary="stub",
            weights_root="stub",
            seed=7,
            soft_start_lr=rate,
        )
    assert not (tmp_path / "run").exists()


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


@pytest.mark.parametrize(
    "interval,expected", [(None, list(range(5))), (1, [1]), (0, []), (99, [4])]
)
@pytest.mark.parametrize("resident", [False, True, "restart"])
def test_ef2_refreshes_current_sequence_and_preserves_target(
    tmp_path, monkeypatch, interval, expected, resident
):
    from proteinhunters import model_catalog
    from proteinhunters.design_features import FeatureArchive

    monkeypatch.setattr(model_catalog, "local_dependencies", lambda *args: [])
    prepared_jobs = []
    sessions = []
    evaluated_ids = []
    endpoint_ids = []
    hashed_files = []
    streaming_sha256 = h.sha256

    def record_hash(path):
        digest = streaming_sha256(path)
        hashed_files.append((path.name, digest))
        return digest

    monkeypatch.setattr(h, "sha256", record_hash)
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
            "meta/lm_rows": ("m", 5),
            "lm/ids": (
                "i",
                np.array(
                    [
                        0,
                        *[
                            h.EsmcSequenceFeatures.TOKEN_IDS[aa]
                            for aa in json.loads(job)["sequences"][0]["protein"][
                                "sequence"
                            ]
                        ],
                        2,
                        13,
                    ],
                    dtype="<i4",
                ),
            ),
            "lm/token_to_row": ("i", np.array([1, 2, 4], dtype="<i4")),
        }
        archive.write(output)
        return output, {"native_fixture": True}

    class Session:
        supports_feature_refresh = bool(resident)

        def __init__(self, _binary, _bundle, features, _output, **kwargs):
            assert kwargs["bf16"] and kwargs["msa_mode"] == "detached"
            assert kwargs["cuda_graph"] == (interval is not None)
            self.closed = False
            self.calls = 0
            self.features = features
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def refresh_features(self, features):
            assert not self.closed
            if resident is True:
                self.features = features
            return resident is True

        def evaluate(self, pseudo, gradient=True, *, cutoff_inter, topk_intra):
            assert not self.closed
            assert (cutoff_inter, topk_intra) == (20.0, 2)
            self.calls += 1
            if not gradient:
                endpoint_ids.append(
                    FeatureArchive(self.features).tensor("lm/ids", "i", 5).tolist()
                )
            if gradient:
                evaluated_ids.append(
                    FeatureArchive(self.features).tensor("lm/ids", "i", 5).tolist()
                )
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
    if interval is not None:
        assert hashed_files == []
    assert [entry["before_step"] for entry in record["feature_refreshes"]] == expected
    endpoint_count = 2 if interval is None or interval > 0 else 0
    assert len(prepared_jobs) == (
        1 if interval is None else len(expected) + 1 + endpoint_count
    )
    endpoints = record["endpoint_feature_refreshes"]
    assert [entry["endpoint"] for entry in endpoints] == (
        ["initial", "final"] if endpoint_count else []
    )
    if endpoint_count:
        assert endpoints[-1]["sequence"] == sequence
        assert all(
            entry["sequence"][0] == "C" and entry["ligand_visible"]
            for entry in endpoints
        )
        assert all(entry["feature_inputs"] for entry in endpoints)
        if interval is None:
            assert len(hashed_files) == 4
            assert [
                list(entry["feature_inputs"].values())[0] for entry in endpoints
            ] == [dict(hashed_files[:2]), dict(hashed_files[2:])]
            assert all(
                "feature_inputs" not in entry for entry in record["feature_refreshes"]
            )
        assert endpoint_ids == [
            [
                0,
                *[h.EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in entry["sequence"]],
                2,
                13,
            ]
            for entry in endpoints
        ]
    assert all(job["sequences"][1:] == source["sequences"][1:] for job in prepared_jobs)
    if interval is None:
        expected_ids = [
            [
                0,
                *[h.EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in entry["sequence"]],
                2,
                13,
            ]
            for entry in record["feature_refreshes"]
        ]
        assert evaluated_ids == expected_ids
        assert evaluated_ids[0][1] == 23  # Fixed cysteine is present at step zero.
        assert len(sessions) == (1 if resident is True else 8)
        assert record["feature_refresh_skips"] == []
    else:
        assert [
            job["sequences"][0]["protein"]["sequence"] for job in prepared_jobs[1:]
        ] == [entry["sequence"] for entry in record["feature_refreshes"] + endpoints]
    assert all(entry["sequence"][0] == "C" for entry in record["feature_refreshes"])
    assert all(session.closed for session in sessions)
    assert record["language_model_gradient"] is False
    assert sum(session.calls for session in sessions) == 7
    if interval == 1:
        assert len(sessions) == (1 if resident is True else 4)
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


@pytest.mark.parametrize(
    ("target", "overrides", "expected"),
    [
        (
            {"protein": {"id": "B", "sequence": "D"}},
            {},
            {"cutoff_inter": 20.0, "topk_intra": 2},
        ),
        ({"ligand": {"id": "B", "ccdCodes": ["SAM"]}}, {}, {}),
        (
            {"protein": {"id": "B", "sequence": "D"}},
            {"topk_intra": 6},
            {"cutoff_inter": 20.0, "topk_intra": 6},
        ),
    ],
)
def test_hallucination_contact_settings_by_target(
    tmp_path, monkeypatch, target, overrides, expected
):
    monkeypatch.setattr(h, "prepare_protein_design", stub_features)
    job = {"sequences": [{"protein": {"id": "A", "sequence": "AA"}}, target]}
    _, record = h.hallucinate(
        json.dumps(job).encode(),
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root="stub",
        seed=7,
        steps=0,
        loss_weights=overrides,
    )
    assert record["loss_weights"] == expected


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

        def evaluate(self, pseudo, gradient=True, **kwargs):
            return 1.0, np.broadcast_to(np.arange(20, dtype=np.float32), pseudo.shape)

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    source = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "WW"}},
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


@pytest.mark.parametrize("mode", ["dual_apo", "ligand_masked"])
def test_endpoint_lm_state_covers_contexts_apo_and_final_mask_regime(
    tmp_path, monkeypatch, mode
):
    from proteinhunters import model_catalog
    from proteinhunters.design_features import FeatureArchive
    from proteinhunters.objectives import TargetPlan

    monkeypatch.setattr(model_catalog, "local_dependencies", lambda *args: [])
    monkeypatch.setattr(TargetPlan, "distance_groups", lambda *args, **kwargs: [])
    source = {"sequences": [{"protein": {"id": "A", "sequence": "AA"}}]}
    if mode == "dual_apo":
        source["sequences"] += [
            {"protein": {"id": "B", "sequence": "D", "unpairedMsa": ">q\nD\n"}},
            {"protein": {"id": "C", "sequence": "E", "unpairedMsa": ">q\nE\n"}},
        ]
        options = {"target_plan": TargetPlan.build(source, mode="dual"), "w_apo": 0.5}
    else:
        source["sequences"].append({"ligand": {"id": "B", "ccdCodes": ["SAM"]}})
        options = {"ligand_masked_steps": 3}
    evaluated = []
    prepared = []

    def prepare(job, output, **kwargs):
        document = json.loads(job)
        sequence = document["sequences"][0]["protein"]["sequence"]
        tokens = 2 + len(document["sequences"]) - 1
        prepared.append(document)
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", tokens),
            "design_mask": ("i", np.array([1, 1] + [0] * (tokens - 2), dtype="<i4")),
            "meta/lm_rows": ("m", tokens + 2),
            "lm/ids": (
                "i",
                np.array(
                    [
                        0,
                        *[h.EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in sequence],
                        *([13] * (tokens - 2)),
                        2,
                    ],
                    dtype="<i4",
                ),
            ),
            "lm/token_to_row": ("i", np.arange(1, tokens + 1, dtype="<i4")),
        }
        archive.write(output)
        return output, {"fixture": True}

    class Session:
        supports_feature_refresh = True

        def __init__(self, binary, bundle, features, output, **kwargs):
            self.features = features

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            pass

        def refresh_features(self, features):
            self.features = features
            return True

        def evaluate(self, pseudo, gradient=True, **kwargs):
            archive = FeatureArchive(self.features)
            rows = archive.metadata("meta/lm_rows")
            ids = archive.tensor("lm/ids", "i", rows)[1:3].tolist()
            query = "".join(h.AA20[i] for i in pseudo[:2].argmax(-1))
            if not gradient:
                assert ids == [h.EsmcSequenceFeatures.TOKEN_IDS[aa] for aa in query]
            evaluated.append((gradient, archive.metadata("meta/tokens"), query))
            derivative = np.broadcast_to(
                np.arange(20, dtype=np.float32), pseudo.shape
            ).copy()
            return float((pseudo * derivative).sum()), derivative if gradient else None

    monkeypatch.setattr(h, "prepare_protein_design", prepare)
    monkeypatch.setattr(h, "GradientSession", Session)
    sequence, record = h.hallucinate(
        json.dumps(source).encode(),
        tmp_path / "run",
        featurizer="stub",
        gradient_binary="stub",
        weights_root=tmp_path,
        model="esmfold2",
        seed=7,
        steps=3,
        fixed_positions={0: "C"},
        **options,
    )
    endpoints = record["endpoint_feature_refreshes"]
    assert [entry["endpoint"] for entry in endpoints] == ["initial", "final"]
    assert endpoints[-1]["sequence"] == sequence
    assert all(
        entry["sequence"][0] == "C"
        and entry["ligand_visible"] == (mode != "ligand_masked")
        for entry in endpoints
    )
    expected_contexts = (
        {"target-1", "target-2", "apo"} if mode == "dual_apo" else {"joint"}
    )
    assert all(set(entry["feature_inputs"]) == expected_contexts for entry in endpoints)
    forwards = [tokens for gradient, tokens, _ in evaluated if not gradient]
    assert forwards == ([3, 3, 2] * 2 if mode == "dual_apo" else [2, 2])
    if mode == "ligand_masked":
        assert [tokens for gradient, tokens, _ in evaluated if gradient] == [2, 2, 2]
        assert len(record["feature_refreshes"]) == 3
        assert all(not entry["ligand_visible"] for entry in record["feature_refreshes"])
    assert all(
        document["sequences"][1:] == source["sequences"][1:]
        for document in prepared
        if len(document["sequences"]) == len(source["sequences"])
    )


def test_gradient_session_detach_recycle_state_flag_and_provenance(
    tmp_path, monkeypatch
):
    from proteinhunters.gradients import GradientSession
    from proteinhunters.workflows.generate import build_parser

    parsed = build_parser().parse_args(
        [
            "--model",
            "boltz2",
            "--workflow",
            "hallucination",
            "--target-seq",
            "ACDEFG",
            "--binder-length",
            "10",
            "--hallucination-recycles",
            "1",
            "--hallucination-detach-recycle-state",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert parsed.hallucination_recycles == 1
    assert parsed.hallucination_detach_recycle_state is True

    binary = tmp_path / "design_server"
    binary.write_bytes(b"stub")
    bundle = tmp_path / "af3am-boltz2"
    bundle.mkdir()
    (bundle / "boltz2.int8.bin.zst").write_bytes(b"weights")
    features = tmp_path / "features"
    features.mkdir()
    (features / "model.idx").write_text(
        "m batch.tokens 5\nm batch.numMsa 1\nm batch.sequences 1\n"
    )
    (features / "model.bin").write_bytes(b"feat")

    launched = []

    class FakeProc:
        def __init__(self, command, **_kwargs):
            launched.append(command)
            raise RuntimeError("stop-after-command-capture")

    monkeypatch.setattr("proteinhunters.gradients.subprocess.Popen", FakeProc)

    for detach in (False, True):
        session = GradientSession(
            binary,
            bundle,
            features,
            tmp_path / f"run-{int(detach)}",
            tokens=5,
            model="boltz2",
            recycles=1,
            detach_recycle_state=detach,
        )
        assert session.provenance["detach_recycle_state"] is detach
        if detach:
            assert "detached recycle state" in session.provenance["scope"]
        else:
            assert "full backprop through every pass" in session.provenance["scope"]
        with pytest.raises(RuntimeError, match="stop-after-command-capture"):
            session.start()

    assert "--recycles=1" in launched[0]
    assert "--detach-recycle-state" not in launched[0]
    assert "--recycles=1" in launched[1]
    assert "--detach-recycle-state" in launched[1]


def test_resident_hallucination_pool_reuses_features_and_worker(tmp_path):
    from proteinhunters.hallucination import ResidentHallucinationPool

    prep_calls = []
    worker_starts = []
    worker_closes = []

    class FakeWorker:
        def __init__(self, label):
            self.label = label
            self.entered = False
            self.closed = False

        def __enter__(self):
            self.entered = True
            worker_starts.append(self.label)
            return self

        def close(self):
            self.closed = True
            worker_closes.append(self.label)

    with ResidentHallucinationPool(tmp_path / "pool") as pool:
        k1 = ("job1", 7)
        f1, p1, r1 = pool.get_or_prepare(
            k1, lambda d: (prep_calls.append(d) or d / "f", {"ok": 1})
        )
        w1, wr1 = pool.get_or_start_worker(k1, lambda d: FakeWorker(d.name))
        assert not r1 and not wr1

        # Second design with same key reuses features and worker
        f2, p2, r2 = pool.get_or_prepare(
            k1, lambda d: (prep_calls.append(d) or d / "f", {"ok": 1})
        )
        w2, wr2 = pool.get_or_start_worker(k1, lambda d: FakeWorker(d.name))
        assert r2 and wr2
        assert f2 == f1 and p2 == p1 and w2 is w1
        assert len(prep_calls) == 1 and len(worker_starts) == 1

        # Different key closes previous worker and starts fresh
        k2 = ("job2", 7)
        f3, _, r3 = pool.get_or_prepare(
            k2, lambda d: (prep_calls.append(d) or d / "f", {"ok": 2})
        )
        w3, wr3 = pool.get_or_start_worker(k2, lambda d: FakeWorker(d.name))
        assert not r3 and not wr3 and w3 is not w1
        assert w1.closed and len(worker_closes) == 1

    assert w3.closed and len(worker_closes) == 2
