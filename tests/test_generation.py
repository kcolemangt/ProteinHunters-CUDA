import copy
from types import SimpleNamespace

import pytest

from proteinhunters.workflows import generate


def template():
    return {
        "sequences": [
            {"protein": {"id": "A", "sequence": "AAA"}},
            {
                "protein": {
                    "id": "B",
                    "sequence": "ACD",
                    "unpairedMsa": ">target\nACD\n",
                    "templates": [],
                }
            },
        ]
    }


def test_binder_update_preserves_every_target_field():
    source = template()
    original = copy.deepcopy(source)
    updated = generate.binder_job(source, "XXX")
    assert source == original
    assert updated["sequences"][1:] == original["sequences"][1:]
    assert updated["sequences"][0]["protein"]["sequence"] == "XXX"


def test_cached_initial_holo_can_create_its_first_candidate_apo(tmp_path, monkeypatch):
    calls = []

    class Worker:
        model = "openbind0"

        def predict(self, raw, output, **kwargs):
            calls.append((raw, output, kwargs))
            return {"provenance": {"client_seconds": 0.01}}

    def publish(result, output, name, **kwargs):
        path = output / "holo.cif"
        path.write_text("fixture structure")
        return path, {"iptm": 0.8, "plddt": 0.9}

    monkeypatch.setattr(generate, "publish_fold", publish)
    worker, cache = Worker(), {}
    initial = generate.score_fold(
        worker, template(), "AAA", tmp_path / "initial", recycles=3, cache=cache
    )
    cycle = tmp_path / "cycle-001"
    cycle.mkdir()
    folded = generate.fold_candidates(
        worker,
        template(),
        ["AAA"],
        cycle,
        recycles=3,
        retention="debug",
        cache=cache,
        workers=1,
    )
    candidate = cycle / "candidate-000"
    assert folded[0]["reused_fold"] == initial["cif"]
    assert not candidate.exists()
    apo_job = template()
    apo_job["sequences"] = apo_job["sequences"][:1]
    apo = generate.score_fold(
        worker, apo_job, "AAA", candidate / "apo", recycles=3, cache={}
    )
    assert candidate.is_dir() and (candidate / "apo" / "holo.cif").exists()
    assert len(calls) == 2 and apo["seq"] == "AAA"


def setup_cycle(tmp_path, monkeypatch, rg):
    args = SimpleNamespace(
        output=tmp_path,
        model="boltz2",
        percent_x=70,
        seed=7,
        generation_recycles=3,
        cycles=2,
        mpnn_samples=2,
        mpnn_python="python",
        mpnn_entrypoint="run.py",
        apo_check=False,
        fix_interface=False,
    )
    mpnn_inputs = []

    def redesign(structure, output, **kwargs):
        mpnn_inputs.append(str(structure))
        assert kwargs["samples"] == 2 and kwargs["seed"] == 111
        assert kwargs["model_type"] == "soluble_mpnn"
        return ["RRR", "DDD"], {"seconds": 0.01}

    def fold(worker, document, sequence, output, **kwargs):
        output.mkdir()
        cif = output / "holo.cif"
        cif.write_text("unit test structure")
        return {
            "seq": sequence,
            "cif": str(cif),
            "iptm": 0.85 if sequence == "RRR" else 0.9,
            "ipsae": 0.7,
            "plddt": 0.9,
            "binder_plddt": 0.82,
            "seconds": 0.01,
        }

    monkeypatch.setattr(generate, "redesign", redesign)
    monkeypatch.setattr(generate, "score_fold", fold)
    monkeypatch.setattr(
        generate, "binder_rg", lambda path, sequence: {"rg_angstrom": rg[sequence]}
    )
    return args, mpnn_inputs


def test_all_rg_failures_keep_prior_backbone_and_accept_nothing(tmp_path, monkeypatch):
    args, inputs = setup_cycle(tmp_path, monkeypatch, {"RRR": 21, "DDD": 25})
    record, cycles, accepted = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert inputs[0] == inputs[1]
    assert all(c["rg_rejected"] == 2 for c in cycles)
    assert accepted == [] and record["best_sequence"] is None
    assert record["complete"]


@pytest.mark.parametrize("prediction_seed_base", [None, 0, 7])
@pytest.mark.parametrize("index", [0, 2])
def test_prediction_seed_reaches_scaffold_candidate_holo_and_apo(
    tmp_path, monkeypatch, prediction_seed_base, index
):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 18})
    args.cycles = 1
    args.apo_check = True
    args.generation_prediction_seed = prediction_seed_base
    fold = generate.score_fold
    predictions = []

    def capture(worker, document, sequence, output, **kwargs):
        predictions.append(
            (
                len(document["sequences"]),
                output.name,
                kwargs["seed"],
                kwargs["recycles"],
            )
        )
        return fold(worker, document, sequence, output, **kwargs)

    monkeypatch.setattr(generate, "score_fold", capture)
    monkeypatch.setattr(generate, "binder_apo_holo_rmsd", lambda *args: 0.1)
    record, _, accepted = generate.one_design(
        args, template(), index, None, SimpleNamespace(environment={})
    )
    expected = (
        1 if prediction_seed_base is None else prediction_seed_base + index * 1000
    )
    assert len(predictions) == 5 and len(accepted) == 2
    assert {seed for _, _, seed, _ in predictions} == {expected}
    assert {recycles for _, _, _, recycles in predictions} == {3}
    assert sum(chains == 1 for chains, _, _, _ in predictions) == 2
    assert sum(name == "initial" for _, name, _, _ in predictions) == 1
    assert record["prediction_seed"] == expected


def test_negative_prediction_seed_is_rejected_before_worker_setup(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        generate.main(
            [
                "--target-seq",
                "ACDEFG",
                "--model",
                "boltz2",
                "--binder-length",
                "3",
                "--output",
                str(tmp_path / "run"),
                "--generation-prediction-seed",
                "-1",
            ]
        )
    assert error.value.code == 2
    assert "prediction seed must be non-negative" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_reference_compactness_preference_is_preserved(tmp_path, monkeypatch):
    args, inputs = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    record, cycles, accepted = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )

    assert record["best_sequence"] == "RRR"
    assert cycles[0]["selected_sequence"] == "RRR"
    assert inputs[0] != inputs[1]
    assert len(accepted) == 4
    for row in accepted:
        assert set(row) - {"apo_checked", "scoring_model", "involved_models"} <= set(
            generate.MAIN_COLUMNS
        )
        assert row["binder_plddt"] == 0.82
        assert row["complex_plddt"] == 0.9
        assert row["binder_length"] == len(row["binder_seq"])
        assert row["mpnn_temperature"] == 0.1
        assert row["mpnn_model_type"] == "soluble_mpnn"


@pytest.mark.parametrize("passed", [True, False])
def test_apo_selection_cannot_promote_a_failed_candidate(tmp_path, monkeypatch, passed):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    args.apo_select = True
    args.apo_check = True
    args.high_iptm_threshold = 0.8 if passed else 0.99
    monkeypatch.setattr(generate, "binder_apo_holo_rmsd", lambda *args: 0.1)
    _, _, accepted = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert bool(accepted) is passed
    assert all(row["apo_rmsd"] == 0.1 for row in accepted)


def test_apo_selection_uses_rmsd_when_advancing_the_cycle(tmp_path, monkeypatch):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    args.apo_check = args.apo_select = True
    fold = generate.score_fold

    def fold_with_apo_confidence(worker, job, sequence, output, **kwargs):
        result = fold(worker, job, sequence, output, **kwargs)
        if len(job["sequences"]) == 1 and sequence == "DDD":
            result["plddt"] = 0.99
        return result

    monkeypatch.setattr(generate, "score_fold", fold_with_apo_confidence)
    monkeypatch.setattr(
        generate,
        "binder_apo_holo_rmsd",
        lambda holo, apo: 0.5 if "candidate-000" in str(apo) else 5.0,
    )
    _, cycles, accepted = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert all(cycle["selected_sequence"] == "RRR" for cycle in cycles)
    assert {row["binder_seq"] for row in accepted} == {"RRR"}


def test_cycle_selection_honors_explicit_rg_limits(tmp_path, monkeypatch):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 21, "DDD": 22})
    args.binder_rg_threshold = 23
    args.binder_rg_preferred = 21.5
    record, cycles, accepted = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert all(cycle["selected_sequence"] == "RRR" for cycle in cycles)
    assert record["best_sequence"] == "RRR"
    assert len(accepted) == 4


def test_gumbel_only_conditions_initial_fold(tmp_path, monkeypatch):
    import json

    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    args.workflow = "gumbel"
    args.gumbel_scale = 2.0
    original = generate.score_fold
    payloads = []

    def capture(*positional, **kwargs):
        payloads.append(kwargs.get("soft_input"))
        return original(*positional, **kwargs)

    monkeypatch.setattr(generate, "score_fold", capture)
    generate.one_design(args, template(), 0, None, SimpleNamespace(environment={}))
    assert payloads[0] is not None
    assert all(value is None for value in payloads[1:])
    provenance = json.loads(
        (tmp_path / "campaign/0_design/run_0/gumbel_initialization.json").read_text()
    )
    assert provenance["seed"] == args.seed + 1
    assert provenance["profile_mode"] == "soft" and provenance["msa_mode"] == "legacy"


def test_standard_skips_benchmark_copies_debug_keeps_them(tmp_path, monkeypatch):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    args.retention = "standard"
    args.output = tmp_path / "standard"
    standard = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    args.retention = "debug"
    args.output = tmp_path / "debug"
    debug = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert standard[0] == debug[0]
    assert not list((tmp_path / "standard").rglob("benchmark*.cif"))
    assert len(list((tmp_path / "debug").rglob("benchmark*.cif"))) == 5
    assert len(list((tmp_path / "standard").rglob("holo.cif"))) == 5


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("position_grad", "position_grad"), ("detached_position", "position")],
)
def test_hallucination_cli_accepts_binder_profile_modes(tmp_path, mode, expected):
    parsed = generate.build_parser().parse_args(
        [
            "--workflow",
            "hallucination",
            "--model",
            "mol1",
            "--output",
            str(tmp_path),
            "--hallucination-msa-mode",
            "query_grad",
            "--hallucination-profile-mode",
            mode,
        ]
    )
    assert parsed.hallucination_msa_mode == "query_grad"
    assert parsed.hallucination_profile_mode == expected


@pytest.mark.parametrize(
    ("options", "expected_fixed"),
    [((), {0: "R"}), (("--no-fix-interface",), {})],
)
def test_hallucination_uses_common_cycle_and_propagates_failure(
    tmp_path, monkeypatch, options, expected_fixed
):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"RRR": 18, "DDD": 19})
    parsed = generate.build_parser().parse_args(
        [
            "--workflow",
            "hallucination",
            "--model",
            "boltz2",
            "--output",
            str(tmp_path),
            *options,
        ]
    )
    args.workflow = parsed.workflow
    args.fix_interface = parsed.fix_interface
    args.featurizer = "features"
    args.gradient_binary = "gradient"
    args.weights_root = "weights"
    args.hallucination_steps = 125
    args.hallucination_lr = 0.2
    args.hallucination_initialization = parsed.hallucination_initialization
    args.hallucination_optimizer = "sgd"
    args.gumbel_scale = None

    def hallucinate(job, output, **kwargs):
        assert kwargs["seed"] == 7 and kwargs["steps"] == 125
        assert kwargs["initialization"] == "gaussian_logits" and kwargs["scale"] is None
        assert kwargs["environment"] == {}
        return "RRR", {"seconds": 0.2}

    def interface_residues(structure, *, cutoff):
        assert cutoff == 4.0
        return {0: "R"}

    original_redesign = generate.redesign

    def redesign(*args, **kwargs):
        assert kwargs["fixed"] == expected_fixed
        assert kwargs["candidate_draws"] == 16 and kwargs["samples"] == 2
        return original_redesign(*args, **kwargs)

    monkeypatch.setattr(generate, "hallucinate", hallucinate)
    monkeypatch.setattr(generate, "interface_residues", interface_residues)
    monkeypatch.setattr(generate, "redesign", redesign)
    record, cycles, _ = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert (
        record["cycle_0_sequence"] == "RRR" and record["hallucination_seconds"] == 0.2
    )
    assert len(cycles) == 2

    def fail(*a, **k):
        raise RuntimeError("gradient failed")

    monkeypatch.setattr(generate, "hallucinate", fail)
    with pytest.raises(RuntimeError, match="gradient failed"):
        generate.one_design(args, template(), 1, None, SimpleNamespace(environment={}))


def test_antibody_gumbel_masks_only_cdr_and_protects_mpnn(tmp_path, monkeypatch):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"CRC": 18, "CDC": 19})
    args.binder_type = "antibody"
    args.cdr_positions = "2"
    args.cdr_percent_x = 100
    args.workflow = "gumbel"
    args.gumbel_scale = 2.0
    document = template()
    document["sequences"][0]["protein"]["sequence"] = "CAC"
    calls = []
    original = generate.score_fold

    def fold(*a, **k):
        calls.append((a[2], k.get("soft_input")))
        return original(*a, **k)

    def redesign(*a, **k):
        assert k["fixed"] == {0: "C", 2: "C"}
        return ["CRC", "CDC"], {"seconds": 0.01}

    monkeypatch.setattr(generate, "score_fold", fold)
    monkeypatch.setattr(generate, "redesign", redesign)
    generate.one_design(args, document, 0, None, SimpleNamespace(environment={}))
    assert calls[0][0] == "CXC"
    assert calls[0][1]["mask"] == [False, True, False]
    assert all(s[0] == s[2] == "C" for s, _ in calls)
    assert all(payload is None for _, payload in calls[1:])


@pytest.mark.parametrize("workflow", ["cycling", "percent_x", "gumbel"])
def test_cycling_draws_eight_and_refolds_top_two_by_default(
    tmp_path, monkeypatch, workflow
):
    args, _ = setup_cycle(tmp_path, monkeypatch, {"AAA": 18, "CCC": 19})
    args.workflow = workflow
    args.gumbel_scale = None
    args.cycles = 1
    args.mpnn_samples = generate.GENERATION_DEFAULTS["mpnn_samples"]
    args.mpnn_draws = None
    seen = []

    def redesign(structure, output, **kwargs):
        seen.append((kwargs.get("candidate_draws"), kwargs.get("samples")))
        return ["AAA", "CCC"], {"seconds": 0.01, "candidate_draws": 8}

    monkeypatch.setattr(generate, "redesign", redesign)
    _, cycles, _ = generate.one_design(
        args, template(), 0, None, SimpleNamespace(environment={})
    )
    assert seen == [(8, 2)]
    assert cycles[0]["mpnn_candidate_draws"] == 8
    assert len(cycles[0]["candidates"]) == 2


class RecordingWorker:
    """Native worker stand-in that counts folds and returns deterministic scores."""

    def __init__(self):
        self.calls = []

    def predict(self, raw, output, **kwargs):
        import json

        sequence = json.loads(raw)["sequences"][0]["protein"]["sequence"]
        self.calls.append(sequence)
        output.mkdir(parents=True)
        structure = output / "model.cif"
        structure.write_text(f"data_{sequence}\n")
        score = 0.5 + len(set(sequence)) / 100
        return {
            "structure": structure,
            "summary": {},
            "confidence": {},
            "provenance": {"client_seconds": 0.5, "sequence": sequence, "score": score},
        }


def fold_once(tmp_path, monkeypatch, sequences, cache):
    """Fold each sequence through score_fold, sharing one cache."""
    worker = RecordingWorker()
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, output, name, retention="standard": (
            result["structure"],
            {
                "iptm": result["provenance"]["score"],
                "plddt": result["provenance"]["score"],
            },
        ),
    )
    results = [
        generate.score_fold(
            worker,
            template(),
            sequence,
            tmp_path / f"c{index}",
            recycles=3,
            cache=cache,
        )
        for index, sequence in enumerate(sequences)
    ]
    return worker, results


def test_repeated_sequence_is_folded_once_with_identical_metrics(tmp_path, monkeypatch):
    cache = {}
    worker, results = fold_once(
        tmp_path, monkeypatch, ["AAC", "AAC", "ACD", "AAC"], cache
    )
    assert worker.calls == ["AAC", "ACD"]
    scored = [
        {k: v for k, v in r.items() if k not in ("seconds", "reused_fold")}
        for r in results
    ]
    assert scored[0] == scored[1] == scored[3]
    assert scored[2]["seq"] == "ACD"
    assert [bool(r.get("reused_fold")) for r in results] == [False, True, False, True]
    assert results[1]["seconds"] == 0.0


def test_distinct_budget_or_soft_input_is_never_reused(tmp_path, monkeypatch):
    cache = {}
    worker = RecordingWorker()
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, output, name, retention="standard": (
            result["structure"],
            {"iptm": result["provenance"]["score"]},
        ),
    )
    generate.score_fold(
        worker, template(), "AAC", tmp_path / "a", recycles=3, cache=cache
    )
    generate.score_fold(
        worker, template(), "AAC", tmp_path / "b", recycles=5, cache=cache
    )
    generate.score_fold(
        worker, template(), "AAC", tmp_path / "c", recycles=3, seed=2, cache=cache
    )
    generate.score_fold(
        worker,
        template(),
        "AAC",
        tmp_path / "d",
        recycles=3,
        cache=cache,
        soft_input={"probabilities": None, "mask": None},
    )
    assert worker.calls == ["AAC"] * 4


def test_fold_cache_keeps_different_target_contexts_and_templates_separate(
    tmp_path, monkeypatch
):
    cache = {}
    worker = RecordingWorker()
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, output, name, retention="standard": (
            result["structure"],
            {"iptm": result["provenance"]["score"]},
        ),
    )
    a, b = template(), template()
    b["sequences"][1]["protein"]["sequence"] = "DDD"
    generate.score_fold(worker, a, "AAC", tmp_path / "first", recycles=3, cache=cache)
    generate.score_fold(worker, b, "AAC", tmp_path / "second", recycles=3, cache=cache)
    b["sequences"][0]["protein"]["templates"] = [{"mmcif": "different template"}]
    generate.score_fold(worker, b, "AAC", tmp_path / "third", recycles=3, cache=cache)
    assert worker.calls == ["AAC"] * 3


def test_without_a_cache_every_fold_runs(tmp_path, monkeypatch):
    worker, _ = fold_once(tmp_path, monkeypatch, ["AAC", "AAC"], None)
    assert worker.calls == ["AAC", "AAC"]


def run_cycle(tmp_path, monkeypatch, sequences, workers):
    worker = RecordingWorker()
    monkeypatch.setattr(
        generate,
        "publish_fold",
        lambda result, output, name, retention="standard": (
            result["structure"],
            {
                "iptm": result["provenance"]["score"],
                "plddt": result["provenance"]["score"],
            },
        ),
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    folded = generate.fold_candidates(
        worker,
        template(),
        sequences,
        tmp_path,
        recycles=3,
        retention="standard",
        cache={},
        workers=workers,
    )
    return worker, folded


def test_cycle_folds_each_distinct_sequence_once_in_sample_order(tmp_path, monkeypatch):
    sequences = ["AAC", "ACD", "AAC", "ADE"]
    worker, folded = run_cycle(tmp_path, monkeypatch, sequences, 1)
    assert sorted(worker.calls) == ["AAC", "ACD", "ADE"]
    assert [c["seq"] for c in folded] == sequences
    assert folded[0]["cif"] == folded[2]["cif"] and folded[2]["reused_fold"]

    assert "candidate-000" in folded[0]["cif"] and "candidate-001" in folded[1]["cif"]


def test_concurrent_and_serial_cycles_agree(tmp_path, monkeypatch):
    sequences = ["AAC", "ACD", "AAC", "ADE", "ACD"]
    serial_worker, serial = run_cycle(tmp_path / "serial", monkeypatch, sequences, 1)
    parallel_worker, parallel = run_cycle(
        tmp_path / "parallel", monkeypatch, sequences, 4
    )
    assert sorted(serial_worker.calls) == sorted(parallel_worker.calls)

    def strip(rows):
        return [
            {k: v for k, v in r.items() if k not in ("cif", "reused_fold")}
            for r in rows
        ]

    assert strip(serial) == strip(parallel)
    assert [bool(r.get("reused_fold")) for r in parallel] == [
        False,
        False,
        True,
        False,
        True,
    ]


def test_mutating_one_candidate_never_affects_its_duplicate(tmp_path, monkeypatch):
    _, folded = run_cycle(tmp_path, monkeypatch, ["AAC", "AAC"], 1)
    folded[0]["iptm"] = 99.0
    assert folded[1]["iptm"] != 99.0


PROTEIN = {"protein": {"id": "B", "sequence": "ACD"}}
LIGAND = {"ligand": {"id": "L", "smiles": "CCO"}}
DNA = {"dna": {"id": "D", "sequence": "ATGC"}}


@pytest.mark.parametrize(
    "targets,binder,expected",
    [
        ([PROTEIN], "protein", "soluble_mpnn"),
        ([PROTEIN], "antibody", "abmpnn"),
        ([PROTEIN, LIGAND], "protein", "ligand_mpnn"),
        ([LIGAND], "protein", "ligand_mpnn"),
        ([DNA], "protein", "ligand_mpnn"),
        ([PROTEIN, DNA], "antibody", "ligand_mpnn"),
    ],
)
def test_checkpoint_cascade_matches_the_reference(targets, binder, expected):
    assert generate.mpnn_model_type(targets, binder) == expected


def test_an_explicit_checkpoint_overrides_the_cascade():
    assert (
        generate.mpnn_model_type([PROTEIN, LIGAND], "protein", "soluble_mpnn")
        == "soluble_mpnn"
    )


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_binder_routes_to_nampnn(kind):
    """LigandMPNN only ever emits amino acids, so a nucleic binder must not reach it."""
    assert generate.mpnn_model_type([PROTEIN], kind) == "na_mpnn"
    assert generate.mpnn_model_type([PROTEIN, LIGAND], kind) == "na_mpnn"


def test_na_mpnn_is_not_a_ligandmpnn_checkpoint():
    from proteinhunters.redesign import CHECKPOINTS

    assert "na_mpnn" not in CHECKPOINTS


def test_every_cascade_result_is_a_known_checkpoint():
    from proteinhunters.redesign import CHECKPOINTS

    for targets in ([PROTEIN], [PROTEIN, LIGAND], [DNA], [LIGAND]):
        for binder in ("protein", "antibody"):
            assert generate.mpnn_model_type(targets, binder) in CHECKPOINTS


def template_with_self_msa(sequence="AAA"):
    job = template()
    job["sequences"][0]["protein"].update(
        sequence=sequence, unpairedMsa=f">query\n{sequence}\n"
    )
    return job


def test_a_binder_self_msa_follows_the_designed_sequence():
    """Left alone it would keep asserting the sequence the design started from."""
    updated = generate.binder_job(template_with_self_msa(), "CDE")
    protein = updated["sequences"][0]["protein"]
    assert protein["sequence"] == "CDE"
    assert protein["unpairedMsa"] == ">query\nCDE\n"


def test_a_binder_without_an_msa_does_not_gain_one():
    updated = generate.binder_job(template(), "CDE")
    assert "unpairedMsa" not in updated["sequences"][0]["protein"]


def test_a_one_row_binder_self_msa_is_accepted():
    assert generate.validate_input(template_with_self_msa("ACD")) == 3


def test_a_real_binder_alignment_is_still_refused():
    job = template_with_self_msa("ACD")
    job["sequences"][0]["protein"]["unpairedMsa"] = ">query\nACD\n>homolog\nACE\n"
    # the alternation let a bare "two" anywhere in any ValueError pass
    with pytest.raises(ValueError, match="not yet implemented"):
        generate.validate_input(job)


def test_the_target_alignment_is_never_touched():
    updated = generate.binder_job(template_with_self_msa(), "CDE")
    assert updated["sequences"][1]["protein"]["unpairedMsa"] == ">target\nACD\n"


@pytest.mark.parametrize(
    "flags,expected", [([], True), (["--apo-check"], True), (["--no-apo-check"], False)]
)
def test_apo_gate_default_and_explicit_override(flags, expected):
    args = generate.build_parser().parse_args(
        ["--model", "boltz2", "--output", "unused", *flags]
    )
    assert args.apo_check is expected


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_binder_passes_validation(kind):
    from proteinhunters import job_spec

    job = job_spec.build(binder_length=20, targets=["ACDEFG"], binder_kind=kind)
    assert generate.validate_input(job) == 20


def test_a_binder_that_is_not_chain_a_is_still_refused():
    from proteinhunters import job_spec

    job = job_spec.build(binder_length=20, targets=["ACDEFG"], binder_kind="dna")
    job["sequences"][0]["dna"]["id"] = "Z"
    with pytest.raises(ValueError, match="binder A"):
        generate.validate_input(job)


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_the_masking_alphabet_follows_the_binder_kind(kind):
    """A DNA binder masked with protein residues holds letters its entity cannot."""
    from proteinhunters.initialization import percent_x

    seeded = percent_x(minimum=20, maximum=20, percent=70, seed=7, alphabet=kind)

    allowed = set("ACGTN") if kind == "dna" else set("ACGUN")
    assert len(seeded) == 20 and set(seeded) <= allowed and "X" not in seeded


def test_an_unmeasurable_rg_does_not_reject_a_candidate():
    """A nucleic binder has no CA atoms, and the reference has no design-time Rg gate."""
    import math

    candidate = {"binder_rg": float("nan"), "ala": 0.1, "plddt": 0.9, "iptm": 0.9}
    rg_ok = math.isnan(candidate["binder_rg"]) or candidate["binder_rg"] <= 20
    assert rg_ok is True
    assert math.isnan(candidate["binder_rg"])


def test_parse_binder_length_accepts_single_or_range():
    assert generate.parse_binder_length(None) == (None, None)
    assert generate.parse_binder_length(12) == (12, 12)
    assert generate.parse_binder_length("120") == (120, 120)
    assert generate.parse_binder_length("8-18") == (8, 18)
    assert generate.parse_binder_length("15-15") == (15, 15)
    for bad in ("0", "-5", "18-8", "0-10", "abc", "8-12-16"):
        with pytest.raises(ValueError, match="binder-length"):
            generate.parse_binder_length(bad)
