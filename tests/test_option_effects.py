"""Each `proteinhunters-generate` option, changed, moves a specific recorded value.

Every case runs the same command twice, once as the baseline and once with the
option changed, on the CPU with all workers replaced by recorders
(`cli_recorder`). The assertion names the value that moves, so a test fails if
the option is parsed and then ignored. Usage and help text are never read.
"""

import pytest
from cli_recorder import TARGET, VHH, Workspace, run_cli

from proteinhunters.workflows import generate

TARGET_2 = TARGET[::-1]
COMMON = [
    "--binary", "/bin/true",
    "--mpnn-python", "/bin/true",
    "--mpnn-entrypoint", "/bin/true",
    "--msa-mode", "single",
    "--designs", "1",
    "--cycles", "2",
    "--mpnn-samples", "3",
    "--fold-workers", "1",
]  # fmt: skip
PERCENT_X = [
    "--workflow",
    "percent_x",
    "--model",
    "boltz2",
    "--target-seq",
    TARGET,
    "--binder-length",
    "24",
]
HALLUCINATION = [
    "--workflow", "hallucination", "--model", "boltz2", "--target-seq", TARGET,
    "--binder-length", "24", "--featurizer", "/bin/true", "--gradient-binary", "/bin/true",
    "--hallucination-steps", "5",
]  # fmt: skip
NUCLEIC = [
    "--workflow", "percent_x", "--model", "boltz2", "--target-seq", TARGET, "--binder-type", "dna",
    "--nampnn-entrypoint", "/bin/true", "--binder-length", "24",
]  # fmt: skip
ANTIBODY = [
    "--workflow", "percent_x", "--model", "boltz2", "--target-seq", TARGET, "--binder-type", "antibody",
    "--binder-seq", VHH, "--no-framework-template",
]  # fmt: skip
LIGAND_HALLUCINATION = [
    "--workflow", "hallucination", "--model", "boltz2", "--ligand-ccd", "ATP",
    "--binder-length", "24", "--featurizer", "/bin/true", "--gradient-binary", "/bin/true",
    "--hallucination-steps", "5",
]  # fmt: skip


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    return Workspace(tmp_path_factory.mktemp("cli-effects"))


def command(workspace, kind, add=(), drop=()):
    """Argv for `kind` with `drop` options (and their values) removed, then `add` appended."""
    kinds = {
        "percent_x": PERCENT_X,
        "hallucination": HALLUCINATION,
        "ligand_hallucination": LIGAND_HALLUCINATION,
    }
    if kind == "native_mpnn":
        base = PERCENT_X + COMMON + ["--mpnn-native", str(workspace.native_mpnn_binary)]
    elif kind == "nucleic":
        base = NUCLEIC + COMMON
    elif kind == "antibody":
        base = ANTIBODY + COMMON
    elif kind == "msa_auto":
        base = PERCENT_X + COMMON
        base[base.index("single")] = "auto"
    elif kind == "samples_8":
        base = PERCENT_X + COMMON
        base[base.index("--mpnn-samples") + 1] = "8"
    else:
        base = kinds[kind] + COMMON
    base = base + ["--weights-root", str(workspace.weights_root)]
    kept, i = [], 0
    while i < len(base):
        if base[i] in drop:
            i += 2
        else:
            kept.append(base[i])
            i += 1
    resolved = [
        str(getattr(workspace, item[1:])) if item.startswith("@") else item
        for item in add
    ]
    return kept + resolved


def loss_weight(name):
    return lambda run: run.call("hallucinate")["loss_weights"].get(name)


def hallucinate_field(name):
    return lambda run: run.call("hallucinate").get(name)


def recipe_field(name):
    return lambda run: run.call("hallucinate")["recipe"].get(name)


def call_field(call, name, index=0):
    return lambda run: run.call(call, index).get(name)


def all_fold_field(name):
    return lambda run: [c[name] for c in run.all_calls("fold_candidates")]


def all_redesign_field(name):
    return lambda run: [c[name] for c in run.all_calls("redesign")]


def alanine_bias(index):
    """The alanine logit bias sent to MPNN at one cycle, as a rounded float or None."""

    def observe(run):
        bias = run.call("redesign", index)["bias"]
        return round(float(bias.split(":")[1]), 6) if bias else None

    return observe


def native_weights_dir(run):
    return run.call("NativeSession")["weights"].rsplit("/", 1)[1]


def msa_field(name):
    return call_field("MSASearch", name)


# id, baseline kind, change, options dropped, observed value, baseline value, changed value
CASES = [
    # the ten that had no test before
    ("--worker-startup", "percent_x", ["--worker-startup", "serial"], (),
     call_field("started_workers", "parallel"), True, False),
    ("--worker-startup:policy", "percent_x", ["--worker-startup", "serial"], (),
     lambda run: run.worker_timing["startup_policy"], "parallel", "serial"),
    ("--hallucination-w-intra", "hallucination", ["--hallucination-w-intra", "0.9"], (),
     loss_weight("w_intra"), None, 0.9),
    ("--hallucination-w-inter", "hallucination", ["--hallucination-w-inter", "2.0"], (),
     loss_weight("w_inter"), None, 2.0),
    ("--hallucination-w-helix", "hallucination", ["--hallucination-w-helix", "-0.4"], (),
     loss_weight("w_helix"), None, -0.4),
    ("--hallucination-recycles", "hallucination", ["--hallucination-recycles", "2"], (),
     recipe_field("recycles"), 0, 2),
    ("--hallucination-precision", "hallucination", ["--hallucination-precision", "fp32"], (),
     recipe_field("bf16"), True, False),
    ("--hallucination-activation-cache-mb", "hallucination", ["--hallucination-activation-cache-mb", "512"], (),
     hallucinate_field("activation_cache_mb"), "auto", 512),
    ("--interface-cutoff", "hallucination", ["--interface-cutoff", "6.5"], (),
     lambda run: [c["cutoff"] for c in run.all_calls("interface_residues")], [4.0] * 2, [6.5] * 2),
    ("--mpnn-model", "percent_x", ["--mpnn-model", "protein_mpnn"], (),
     all_redesign_field("model_type"), ["soluble_mpnn"] * 2, ["protein_mpnn"] * 2),
    # other options whose value is recorded at a worker or session boundary
    ("--model", "percent_x", ["--model", "openbind0"], ["--model"],
     call_field("NativeSession", "model"), "boltz2", "openbind0"),
    ("--gpu", "percent_x", ["--gpu", "3"], (),
     call_field("nvidia-smi", "index"), "0", "3"),
    ("--exact", "percent_x", ["--exact"], (),
     call_field("NativeSession", "exact"), False, True),
    ("--retention", "percent_x", ["--retention", "debug"], (),
     all_fold_field("retention"), ["standard"] * 2, ["debug"] * 2),
    ("--fold-workers", "percent_x", ["--fold-workers", "5"], ["--fold-workers"],
     all_fold_field("workers"), [1, 1], [5, 5]),
    ("--mpnn-samples", "percent_x", ["--mpnn-samples", "5"], ["--mpnn-samples"],
     all_fold_field("n"), [3, 3], [5, 5]),
    ("--mpnn-draws", "percent_x", ["--mpnn-draws", "9"], (),
     all_redesign_field("candidate_draws"), [8, 8], [9, 9]),
    ("--generation-recycles", "percent_x", ["--generation-recycles", "1"], (),
     all_fold_field("recycles"), [3, 3], [1, 1]),
    ("--generation-prediction-seed", "percent_x", ["--generation-prediction-seed", "11"], (),
     lambda run: {c["seed"] for c in run.all_calls("score_fold")}, {1}, {11}),
    ("--cyclic", "percent_x", ["--cyclic"], (),
     all_fold_field("cyclic"), [False, False], [True, True]),
    ("--cycle-template", "percent_x", ["--cycle-template"], (),
     all_fold_field("binder_templates"), [False, False], [True, True]),
    ("--mpnn-temperature", "percent_x", ["--mpnn-temperature", "0.5"], (),
     all_redesign_field("temperature"), [0.1, 0.1], [0.5, 0.5]),
    ("--mpnn-seed", "percent_x", ["--mpnn-seed", "5"], (),
     all_redesign_field("seed"), [111, 111], [5, 5]),
    ("--omit-AA", "percent_x", ["--omit-AA", "C,W"], (),
     call_field("redesign", "omit"), "C,P", "C,W,P"),
    ("--no-exclude-P", "percent_x", ["--no-exclude-P"], (),
     call_field("redesign", "omit"), "C,P", "C"),
    ("--alanine-bias", "percent_x", ["--alanine-bias", "on"], (),
     alanine_bias(0), None, -0.5),
    ("--alanine-bias-start", "percent_x", ["--alanine-bias", "on", "--alanine-bias-start", "-1.5"], (),
     alanine_bias(0), None, -1.5),
    ("--alanine-bias-end", "percent_x", ["--alanine-bias", "on", "--alanine-bias-end", "0.3"], (),
     alanine_bias(1), None, 0.3),
    ("--msa-search-binary", "msa_auto", ["--msa-search-binary", "/bin/echo"], (),
     lambda run: str(msa_field("binary")(run)) == "/bin/echo", False, True),
    ("--msa-server", "msa_auto", ["--msa-server", "https://example.invalid/msa"], (),
     msa_field("server"), "https://api.colabfold.com", "https://example.invalid/msa"),
    ("--msa-database-id", "msa_auto", ["--msa-database-id", "db-x"], (),
     msa_field("database_id"), "colabfold-current", "db-x"),
    ("--msa-refresh", "msa_auto", ["--msa-refresh"], (),
     msa_field("refresh"), "False", "True"),
    ("--msa-timeout", "msa_auto", ["--msa-timeout", "7"], (),
     msa_field("timeout"), "1200", "7.0"),
    ("--no-msa-cache", "msa_auto", ["--no-msa-cache"], (),
     lambda run: run.call("MSASearch")["cache"] == "None", False, True),
    ("--weights-root", "percent_x", ["--weights-root", "@alt_weights_root"], ["--weights-root"],
     native_weights_dir, "weights", "alt-weights"),
    ("--cycle-models", "percent_x", ["--cycle-models", "boltz2,openbind0"], (),
     lambda run: [c["model"] for c in run.all_calls("NativeSession")], ["boltz2"], ["boltz2", "openbind0"]),
    ("--mpnn-native", "percent_x", ["--mpnn-native", "@native_mpnn_binary"], (),
     lambda run: run.worker_timing.get("mpnn_native_unavailable", "")[:22], "", "No converted startup c"),
    ("--no-mpnn-native", "native_mpnn", ["--no-mpnn-native"], (),
     lambda run: "mpnn_native_unavailable" in run.worker_timing, True, False),
    ("--mpnn-native-weights", "native_mpnn", ["--mpnn-native-weights", "@native_mpnn_weights"], (),
     lambda run: len(run.all_calls("MpnnNativeSession")), 0, 1),
    ("--nampnn-entrypoint", "nucleic", ["--nampnn-entrypoint", "/bin/false"], ["--nampnn-entrypoint"],
     call_field("redesign_nucleic", "entrypoint"), "/bin/true", "/bin/false"),
    ("--cdr-definition", "antibody", ["--cdr-definition", "kabat"], (),
     call_field("detect_cdr_positions", "scheme"), "imgt", "kabat"),
    ("--binary", "percent_x", ["--binary", "/bin/false"], ["--binary"],
     call_field("NativeSession", "binary"), "/bin/true", "/bin/false"),
    ("--mpnn-python", "percent_x", ["--mpnn-python", "/bin/false"], ["--mpnn-python"],
     call_field("redesign", "python"), "/bin/true", "/bin/false"),
    ("--mpnn-entrypoint", "percent_x", ["--mpnn-entrypoint", "/bin/false"], ["--mpnn-entrypoint"],
     call_field("redesign", "entrypoint"), "/bin/true", "/bin/false"),
    ("--gradient-binary", "hallucination", ["--gradient-binary", "/bin/false"], ["--gradient-binary"],
     hallucinate_field("gradient_binary"), "/bin/true", "/bin/false"),
    ("--featurizer", "hallucination", ["--featurizer", "/bin/false"], ["--featurizer"],
     hallucinate_field("featurizer"), "/bin/true", "/bin/false"),
    ("--hallucination-steps", "hallucination", ["--hallucination-steps", "9"], ["--hallucination-steps"],
     hallucinate_field("steps"), 5, 9),
    ("--hallucination-lr", "hallucination", ["--hallucination-lr", "0.05"], (),
     hallucinate_field("learning_rate"), 0.2, 0.05),
    ("--hallucination-soft-start-lr", "hallucination", ["--hallucination-soft-start-lr", "0.4"], (),
     hallucinate_field("soft_start_lr"), None, 0.4),
    ("--hallucination-optimizer", "hallucination", ["--hallucination-optimizer", "adam"], (),
     hallucinate_field("optimizer"), "sgd", "adam"),
    ("--hallucination-initialization", "hallucination", ["--hallucination-initialization", "uniform"], (),
     hallucinate_field("initialization"), "gaussian_logits", "uniform"),
    ("--hallucination-contacts", "hallucination", ["--hallucination-contacts", "7"], (),
     loss_weight("topk_intra"), None, 7),
    ("--hallucination-w-apo", "hallucination", ["--hallucination-w-apo", "0.5"], (),
     hallucinate_field("w_apo"), 0.0, 0.5),
    ("--hallucination-ligand-masked-steps", "ligand_hallucination", ["--hallucination-ligand-masked-steps", "3"], (),
     hallucinate_field("ligand_masked_steps"), 0, 3),
    ("--hallucination-msa-mode", "hallucination", ["--hallucination-msa-mode", "query_only"], (),
     recipe_field("msa_mode"), "integer_query", "query_only"),
    ("--hallucination-profile-mode", "hallucination", ["--hallucination-profile-mode", "zero"], (),
     recipe_field("profile_mode"), "mean", "zero"),
    ("--hallucination-msa-rows", "hallucination", ["--hallucination-msa-rows", "64"], (),
     recipe_field("msa_rows"), 1024, 64),
    ("--hallucination-preparation-seed", "hallucination", ["--hallucination-preparation-seed", "3"], (),
     hallucinate_field("preparation_seed"), None, 3),
    ("--hallucination-refresh-features-every", "hallucination", ["--hallucination-refresh-features-every", "2"], (),
     hallucinate_field("refresh_features_every"), None, 2),
    ("--no-fix-interface", "hallucination", ["--no-fix-interface"], (),
     lambda run: len(run.all_calls("interface_residues")), 2, 0),
]  # fmt: skip


@pytest.fixture(scope="session")
def baselines(workspace):
    cache = {}

    def baseline(kind):
        if kind not in cache:
            cache[kind] = run_cli(workspace, command(workspace, kind))
        return cache[kind]

    return baseline


@pytest.mark.parametrize(
    "kind, change, drop, observe, before, after",
    [pytest.param(*case[1:], id=case[0]) for case in CASES],
)
def test_option_changes_the_recorded_value(
    workspace, baselines, kind, change, drop, observe, before, after
):
    base = baselines(kind)
    changed = run_cli(workspace, command(workspace, kind, change, drop=drop))
    assert base.result == "ok" and changed.result == "ok"
    assert observe(base) == before
    assert observe(changed) == after


def test_backend_is_parsed_and_read_by_nothing(workspace, baselines):
    """`--backend` has one choice and no reader. If a reader is added, this fails.

    A failure here is a prompt for the owner to decide what the option should do
    and to replace this test with an effect test, not to silence it.
    """
    base = baselines("percent_x")
    with_backend = run_cli(
        workspace, command(workspace, "percent_x", ["--backend", "cuda"])
    )
    rejected = run_cli(
        workspace, command(workspace, "percent_x", ["--backend", "rocm"])
    )
    assert generate.build_parser().get_default("backend") == "cuda"
    assert with_backend.result == "ok"
    assert "invalid choice" in rejected.result
    assert "workflow" in base.reads, "the read spy must be recording attribute reads"
    assert "backend" not in base.reads | with_backend.reads
    assert with_backend.calls == base.calls
    assert with_backend.worker_timing.keys() == base.worker_timing.keys()
