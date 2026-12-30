import sys
from pathlib import Path

import numpy as np
import pytest
from budgets import PATIENT

from proteinhunters.gradients import GradientSession


def worker(tmp_path, mode="valid", **options):
    binary = tmp_path / "stub"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import sys,struct
inp=sys.stdin.buffer;out=sys.stdout.buffer
out.write(struct.pack('<6I',0x50484355,3,2,1,0,1));out.flush()
while True:
 header=inp.read(36)
 if not header:break
 x=inp.read(160)
 if len(header)!=36 or len(x)!=160:raise SystemExit(3)
 command=struct.unpack('<I',header[:4])[0]
"""
        + (
            " raise SystemExit(7)\n"
            if mode == "exit"
            else """
 out.write(struct.pack('<f',1.25))
 if command==1:out.write(struct.pack('<40f',*([2.]*40)))
 out.flush()
"""
        )
    )
    binary.chmod(0o755)
    features = tmp_path / "features"
    features.mkdir()
    (features / "model.idx").write_text(
        "m batch.tokens 2\nm batch.numMsa 1\nm batch.sequences 1\n"
    )
    (features / "model.bin").write_bytes(b"1234")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "boltz2.int8.bin.zst").write_bytes(b"stub checkpoint")
    return GradientSession(
        binary,
        weights,
        features,
        tmp_path / "result",
        tokens=2,
        timeout=PATIENT,
        **options,
    )


def test_forward_gradient_protocol_and_cleanup(tmp_path):
    w = worker(tmp_path)
    with w:
        loss, g = w.evaluate(np.ones((2, 20)) / 20)
        assert loss == 1.25
        np.testing.assert_array_equal(g, 2)
        assert w.evaluate(np.ones((2, 20)), gradient=False) == (1.25, None)
    assert w.closed and w.process.poll() is not None
    assert (tmp_path / "result/gradient.json").exists()


def test_activation_reuse_budget_reaches_native_worker(tmp_path, monkeypatch):
    import subprocess

    commands = []
    original = subprocess.Popen

    def launch(command, **kwargs):
        commands.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with worker(tmp_path, activation_cache_mb=8192) as session:
        session.evaluate(np.ones((2, 20), dtype=np.float32) / 20)
    assert "--activation-cache-mb=8192" in commands[0]


@pytest.mark.parametrize("budget", [-1, True, 1.5])
def test_activation_reuse_rejects_invalid_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="nonnegative integer"):
        worker(tmp_path, activation_cache_mb=budget)


@pytest.mark.parametrize("options", [{"model": "esmfold2"}, {"recycles": 1}])
def test_activation_reuse_rejects_unqualified_paths(tmp_path, options):
    kwargs = {"esm_bundle": tmp_path} if options.get("model") == "esmfold2" else {}
    with pytest.raises(ValueError, match="zero-recycle all-atom"):
        worker(tmp_path, activation_cache_mb=8192, **options, **kwargs)


def test_activation_reuse_allows_all_atom_models(tmp_path, monkeypatch):
    import subprocess

    commands = []
    original = subprocess.Popen

    def launch(command, **kwargs):
        commands.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setenv("PH_WEIGHT_FILE", "boltz2.int8.bin.zst")
    with worker(
        tmp_path,
        model="opendde",
        bin_centers=[1.0, 2.0],
        activation_cache_mb=8192,
    ) as session:
        session.evaluate(np.ones((2, 20), dtype=np.float32) / 20)
    assert "--activation-cache-mb=8192" in commands[0]


def test_activation_reuse_auto_mode(tmp_path, monkeypatch):
    import subprocess

    commands = []
    original = subprocess.Popen

    def launch(command, **kwargs):
        commands.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with worker(tmp_path, activation_cache_mb="auto") as session:
        session.evaluate(np.ones((2, 20), dtype=np.float32) / 20)
    assert "--activation-cache-mb=auto" in commands[0]

    # Auto cleanly disables itself for recycles > 0 and ESMFold2 instead of raising
    (tmp_path / "r").mkdir()
    recycled = worker(tmp_path / "r", activation_cache_mb="auto", recycles=1)
    assert recycled.activation_cache_mb == 0
    ef2_dir = tmp_path / "e"
    ef2_dir.mkdir()
    ef2_feat = ef2_dir / "features"
    ef2_feat.mkdir()
    (ef2_feat / "model.idx").write_text("m meta/tokens 2\nm meta/msa_depth 1\n")
    (ef2_feat / "model.bin").write_bytes(b"0")
    ef2_weights = ef2_dir / "weights"
    ef2_weights.mkdir()
    (ef2_weights / "esmfold2.bin.zst").write_bytes(b"weights")
    esm_dir = ef2_dir / "esmc"
    esm_dir.mkdir()
    (esm_dir / "esmc.bin.zst").write_bytes(b"esmc")
    stub = tmp_path / "stub"
    ef2 = GradientSession(
        stub,
        ef2_weights,
        ef2_feat,
        ef2_dir / "out",
        tokens=2,
        model="esmfold2",
        esm_bundle=esm_dir,
        activation_cache_mb="auto",
    )
    assert ef2.activation_cache_mb == 0


def test_ef2_zero_recycles_overrides_native_checkpoint_default(tmp_path, monkeypatch):
    import subprocess

    session = worker(tmp_path)
    session.model = "esmfold2"
    commands = []
    original = subprocess.Popen

    def launch(command, **kwargs):
        commands.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with session:
        session.evaluate(np.ones((2, 20), dtype=np.float32) / 20)
    assert "--recycles=0" in commands[0]


def test_incomplete_response_retires_worker(tmp_path):
    w = worker(tmp_path, "exit")
    with pytest.raises(RuntimeError, match="Incomplete"):
        w.evaluate(np.ones((2, 20)))
    assert w.closed and w.provenance["status"] == "failed"


def test_invalid_request_never_starts_worker(tmp_path):
    w = worker(tmp_path)
    with pytest.raises(ValueError, match=r"Contact counts must be positive integers"):
        w.evaluate(np.ones((2, 20)), topk_inter=0)
    assert w.process is None
    with pytest.raises(
        ValueError, match=r"Expected finite tokens-by-20 pseudo sequence"
    ):
        w.evaluate(np.full((2, 20), float("nan")))
    assert w.process is None


def test_worker_must_acknowledge_requested_conditioning(tmp_path):
    w = worker(tmp_path)
    p = tmp_path / "stub"
    p.write_text(p.read_text().replace("0x50484355,3,2,1,0,1", "0x50484355,3,2,4,0,1"))
    with pytest.raises(ValueError, match="protocol"):
        w.start()
    assert w.closed and w.process.poll() is not None


@pytest.mark.parametrize("profile,code", [("argmax", 5), ("argmax_grad", 6)])
def test_top_amino_acid_profile_is_acknowledged_by_worker(
    tmp_path, monkeypatch, profile, code
):
    import subprocess

    commands = []
    original = subprocess.Popen

    def launch(command, **kwargs):
        commands.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    session = worker(tmp_path, profile_mode=profile)
    session.binary.write_text(
        session.binary.read_text().replace(
            "0x50484355,3,2,1,0,1", f"0x50484355,3,2,1,{code},1"
        )
    )
    with session:
        loss, gradient = session.evaluate(np.ones((2, 20)) / 20)
    assert loss == 1.25
    np.testing.assert_array_equal(gradient, 2)
    assert "--design-profile=" + profile in commands[0]


@pytest.mark.parametrize("msa_mode", ["legacy", "integer_query", "boltzdesign"])
def test_esmfold2_refuses_unimplemented_alignment_modes(msa_mode):
    with pytest.raises(ValueError, match="ESMFold2 supports"):
        GradientSession(
            "b",
            "w",
            "f",
            "o",
            tokens=2,
            model="esmfold2",
            esm_bundle="esm",
            msa_mode=msa_mode,
        )


@pytest.mark.parametrize("msa_mode", ["query_only", "query_grad"])
def test_fast_trunk_cannot_request_a_query_encoder(msa_mode):
    with pytest.raises(ValueError, match="Fast has no query MSA encoder"):
        GradientSession(
            "b",
            "w",
            "f",
            "o",
            tokens=2,
            model="esmfold2_fast",
            esm_bundle="esm",
            msa_mode=msa_mode,
        )


def test_old_worker_cannot_silently_ignore_distance_restraints(tmp_path):
    legacy = worker(tmp_path)
    path = tmp_path / "restraints.txt"
    path.write_text("PH_DISTANCE_RESTRAINTS 1 1\n0 8 1 1\n0 1\n")
    session = GradientSession(
        legacy.binary,
        legacy.bundle,
        legacy.features,
        legacy.output,
        tokens=2,
        timeout=PATIENT,
        distance_restraints=path,
    )
    with pytest.raises(ValueError, match="protocol version"):
        session.start()
    assert session.closed and session.process.poll() is not None


def test_worker_must_acknowledge_full_prepared_msa(tmp_path):
    w = worker(tmp_path)
    idx = w.features / "model.idx"
    idx.write_text(
        idx.read_text()
        .replace("batch.numMsa 1", "batch.numMsa 4096")
        .replace("batch.sequences 1", "batch.sequences 3")
    )
    w = GradientSession(
        w.binary, w.bundle, w.features, w.output, tokens=2, timeout=PATIENT
    )
    assert w.provenance["msa_requested_rows"] == 4096
    assert w.msa_rows == 3
    with pytest.raises(ValueError, match="protocol"):
        w.start()
    assert w.closed


def test_esmfold2_fast_worker_uses_profile_from_multirow_alignment(tmp_path):
    stub = worker(tmp_path)
    binary = stub.binary
    binary.write_text(
        binary.read_text().replace("0x50484355,3,2,1,0,1", "0x50484355,6,2,1,0,1")
    )
    (stub.features / "model.idx").write_text("m meta/tokens 2\nm meta/msa_depth 1024\n")
    (stub.bundle / "esmfold2_fast.bin.zst").write_bytes(b"stub checkpoint")
    esm_bundle = tmp_path / "esmc"
    esm_bundle.mkdir()
    (esm_bundle / "esmc.bin.zst").write_bytes(b"stub language model")
    with GradientSession(
        binary,
        stub.bundle,
        stub.features,
        stub.output,
        tokens=2,
        timeout=PATIENT,
        model="esmfold2_fast",
        esm_bundle=esm_bundle,
    ) as session:
        assert session.provenance["msa_pool_rows"] == 1024
        assert session.msa_rows == 1
        assert session.evaluate(np.ones((2, 20)), gradient=False) == (1.25, None)


@pytest.mark.parametrize("depth", ["0", "-1", "1.5", "nan", "inf"])
def test_invalid_msa_depth_fails_before_start(tmp_path, depth):
    w = worker(tmp_path)
    idx = w.features / "model.idx"
    idx.write_text(idx.read_text().replace("batch.numMsa 1", "batch.numMsa " + depth))
    with pytest.raises(ValueError, match="MSA depth"):
        GradientSession(w.binary, w.bundle, w.features, w.output, tokens=2)
    assert not w.output.exists()


def test_old_protocol_rejected_without_waiting_for_longer_header(tmp_path):
    w = worker(tmp_path)
    p = tmp_path / "stub"
    p.write_text(
        p.read_text().replace("'<6I',0x50484355,3,2,1,0,1", "'<5I',0x50484355,2,2,1,0")
    )
    with pytest.raises(ValueError, match="protocol version"):
        w.start()
    assert w.closed


def test_design_bins_require_finite_increasing_values(tmp_path):
    import numpy as np
    import pytest

    from proteinhunters.gradients import GradientSession

    args = [
        tmp_path / "binary",
        tmp_path / "weights",
        tmp_path / "features",
        tmp_path / "output",
    ]
    for centers in [np.zeros(64), np.full(64, np.nan), np.arange(1), np.zeros((2, 64))]:
        with pytest.raises(ValueError, match="finite increasing"):
            GradientSession(*args, tokens=2, model="openbind0", bin_centers=centers)
    for bins in (64, 65, 96):
        with pytest.raises(ValueError, match="Missing or empty native input"):
            GradientSession(
                *args,
                tokens=2,
                model="openbind0",
                bin_centers=np.arange(bins, dtype=float),
            )
    with pytest.raises(ValueError, match="integration unavailable"):
        GradientSession(*args, tokens=2, model="bioemu2")

    with pytest.raises(ValueError, match="ESM-C tower bundle"):
        GradientSession(
            *args, tokens=2, model="esmfold2", bin_centers=np.arange(64, dtype=float)
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("case", ["empty", "residue", "geometry", "fused"])
def test_openbind0_only_accepts_native_empty_template_slots(tmp_path, case):
    """'fused' here declares a width but carries no sparse columns, which is refused;
    a real fused slot supplies featuresK/featuresIdx/featuresVal and is accepted."""
    original = worker(tmp_path)
    (original.bundle / "openbind0.int8.bin.zst").write_bytes(b"openbind0 checkpoint")
    features = original.features
    metadata = (
        "m batch.tokens 2\nm batch.numMsa 1\nm batch.sequences 1\n"
        "m template.passes 1\nm template.templates 4\nm template.0.repeat 4\n"
        f"m template.featureWidth {1 if case == 'fused' else 0}\n"
        "i template.0.aatype 0 2\n"
    )
    if case == "geometry":
        metadata += "i template.0.distogramBin 0 2\n"
    (features / "model.idx").write_text(metadata)
    np.array([1 if case == "residue" else 0, 0], dtype="<i4").tofile(
        features / "model.bin"
    )

    def create():
        return GradientSession(
            original.binary,
            original.bundle,
            features,
            tmp_path / "openbind0-result",
            tokens=2,
            model="openbind0",
            bin_centers=np.arange(64),
        )

    if case == "empty":
        actual = create()
        assert actual.process is None and actual.provenance["scope"].startswith(
            "openbind0,"
        )
    else:
        # all three refusals name the template slot; the case-insensitive
        # class was breadth this never needed
        with pytest.raises(ValueError, match="template slot"):
            create()
    assert not (tmp_path / "openbind0-result").exists()


def test_openbind0_worker_receives_exact_bin_file_and_identity(tmp_path):
    original = worker(tmp_path)
    (original.bundle / "openbind0.int8.bin.zst").write_bytes(b"openbind0 checkpoint")
    source = original.binary.read_text()
    validation = """
from pathlib import Path
options = dict(a[2:].split('=',1) for a in sys.argv[1:] if '=' in a)
assert options['family'] == 'openbind0'
values = [float(v) for v in Path(options['design-bin-centers']).read_text().split()]
assert len(values) == 64
assert values[0] == 2.15625 and values[-1] == 21.84375
assert all(b > a for a,b in zip(values,values[1:]))
"""
    source = source.replace(
        "inp=sys.stdin.buffer;", validation + "\ninp=sys.stdin.buffer;"
    )
    original.binary.write_text(source)
    centers = np.linspace(2.15625, 21.84375, 64)
    with GradientSession(
        original.binary,
        original.bundle,
        original.features,
        tmp_path / "openbind0-result",
        tokens=2,
        model="openbind0",
        bin_centers=centers,
        timeout=PATIENT,
    ) as actual:
        loss, _ = actual.evaluate(np.ones((2, 20)) / 20)
        assert loss == 1.25
        assert actual.provenance["model"] == "openbind0"
        assert actual.provenance["design_bin_centers"] == centers.tolist()
    assert (tmp_path / "openbind0-result/design-bin-centers.txt").read_bytes().count(
        b"\n"
    ) == 64


def test_only_verified_models_are_offered_for_gradients():
    """Only verified open models are offered for sequence gradients."""
    from proteinhunters.gradients import CONCATENATED_FEATURE, GRADIENT_MODELS

    assert set(GRADIENT_MODELS) == {
        "boltz2",
        "openbind0",
        "opendde",
        "intellifold2",
        "rosettafold3",
        "openfold3",
        "protenix1",
        "mol1",
        "chai1",
        "esmfold2",
        "esmfold2_fast",
    }

    assert CONCATENATED_FEATURE == set(GRADIENT_MODELS) - {
        "boltz2",
        "chai1",
        "esmfold2",
        "esmfold2_fast",
    }


def test_each_gradient_model_names_its_own_weight_blob():
    from proteinhunters.gradients import GRADIENT_MODELS

    assert GRADIENT_MODELS["openbind0"] == "openbind0"
    assert len(set(GRADIENT_MODELS.values())) == len(GRADIENT_MODELS)


def test_an_empty_template_slot_may_use_either_dialect_restype():
    """Models pad empty templates with restype 0 or 21."""
    from proteinhunters.gradients import EMPTY_TEMPLATE_RESTYPES

    assert EMPTY_TEMPLATE_RESTYPES == {0, 21}


def test_features_are_prepared_in_each_model_s_own_dialect():
    """A stand-in dialect prepares the wrong template and MSA conventions."""
    from proteinhunters.featurization import design_family

    assert design_family("openbind0") == "openbind0"
    assert design_family("opendde") == "opendde"
    assert design_family("boltz2") == "boltz2"


def test_the_mean_profile_requires_the_boltzdesign_msa():
    "Validate and process the requested operation."
    import pytest

    from proteinhunters.gradients import GradientSession

    with pytest.raises(ValueError, match="requires MSA mode"):
        GradientSession(
            "b", "w", "f", "o", tokens=4, msa_mode="legacy", profile_mode="mean"
        )


@pytest.mark.parametrize("msa_mode", ["integer_query", "boltzdesign"])
def test_the_hallucination_pairing_is_not_refused(msa_mode):
    """Both public spellings accept the same mean-profile conditioning."""
    import pytest

    from proteinhunters.gradients import GradientSession

    with pytest.raises(ValueError, match=r"Missing or empty native input") as caught:
        GradientSession(
            "b", "w", "f", "o", tokens=4, msa_mode=msa_mode, profile_mode="mean"
        )
    assert "requires MSA mode" not in str(caught.value)


def test_the_template_query_layernorm_does_not_alias_its_input():
    """Preserve the query input for backward when template output aliases it."""
    native = (
        Path(__file__).resolve().parents[1] / "native/colabfold-cuda/grad/af3tmpl.cuh"
    )
    if not native.is_file():
        pytest.skip(
            "native checkout absent; native/ is gitignored and provisioned separately"
        )
    source = native.read_text()
    assert "(const real*)out == pair" in source, (
        "templateForward must clone the query input when out aliases pair"
    )
    assert source.index("const real* qin") < source.index("lnForward(m.qln"), (
        "the clone must precede the query LayerNorm"
    )


def refresh_worker(tmp_path, response=1):
    from proteinhunters.design_features import FeatureArchive

    session = worker(tmp_path)
    session.model = "esmfold2"
    archive = FeatureArchive.__new__(FeatureArchive)
    archive.entries = {
        "meta/tokens": ("m", 2),
        "design_mask": ("i", np.array([1, 0], dtype="<i4")),
        "target_mask": ("i", np.array([0, 1], dtype="<i4")),
    }
    # FeatureArchive.write requires a new directory.
    import shutil

    shutil.rmtree(session.features)
    archive.write(session.features)
    updated = tmp_path / "updated features"
    archive.write(updated)
    session.binary.write_text(
        f"#!{sys.executable}\n"
        + """
import sys,struct
inp=sys.stdin.buffer;out=sys.stdout.buffer
out.write(struct.pack('<6I',0x50484355,4,2,1,0,1));out.flush()
while True:
 header=inp.read(4)
 if not header:break
 command=struct.unpack('<I',header)[0]
 if command==3:
  length=struct.unpack('<I',inp.read(4))[0]
  path=inp.read(length)
  assert len(path)==length and path.endswith(b'updated features')
  out.write(struct.pack('<I',RESPONSE));out.flush();continue
 assert len(inp.read(32))==32 and len(inp.read(160))==160
 out.write(struct.pack('<f',1.25))
 if command==1:out.write(struct.pack('<40f',*([2.]*40)))
 out.flush()
""".replace("RESPONSE", str(response))
    )
    return session, updated


@pytest.mark.parametrize("response", [0, 1])
def test_resident_refresh_keeps_worker_alive_and_records_batch(tmp_path, response):
    session, updated = refresh_worker(tmp_path, response)
    with session:
        pid = session.process.pid
        original = session.features
        assert session.supports_feature_refresh
        assert session.refresh_features(updated) is bool(response)
        assert session.features == (updated if response else original)
        assert session.process.pid == pid
        assert session.evaluate(np.ones((2, 20)), gradient=False) == (1.25, None)
        assert session.provenance["feature_updates"][0]["status"] == (
            "updated" if response else "restart_required"
        )
    assert session.process.poll() is not None


def test_invalid_refresh_response_retires_worker(tmp_path):
    session, updated = refresh_worker(tmp_path, 7)
    with session, pytest.raises(ValueError, match="refresh response"):
        session.refresh_features(updated)
    assert session.closed and session.provenance["status"] == "failed"


def test_refresh_rejects_changed_design_mask_before_transfer(tmp_path):
    from proteinhunters.design_features import FeatureArchive

    session, updated = refresh_worker(tmp_path)
    archive = FeatureArchive(updated)
    archive.entries["design_mask"] = ("i", np.array([0, 1], dtype="<i4"))
    updated = tmp_path / "changed masks"
    archive.write(updated)
    with session, pytest.raises(ValueError, match="design or target mask"):
        session.refresh_features(updated)
    assert "feature_updates" not in session.provenance


def test_old_worker_requests_restart_for_feature_updates(tmp_path):
    session = worker(tmp_path)
    with session:
        assert not session.supports_feature_refresh
        assert session.refresh_features(tmp_path / "not needed") is False


def test_bonded_feature_holds_only_measured_models():
    """A bond that the trunk does not act on would fold a macrocycle as a linear
    chain under a cyclic label, so membership stays an explicit measured list."""
    from proteinhunters.gradients import BONDED_FEATURE, GRADIENT_MODELS

    assert BONDED_FEATURE == {"boltz2", "mol1", "opendde"}
    assert BONDED_FEATURE <= set(GRADIENT_MODELS)
    for model in ("esmfold2", "esmfold2_fast", "openbind0", "intellifold2"):
        assert model not in BONDED_FEATURE


def test_cyclic_relpos_feature_holds_only_models_that_close():
    """Membership is a geometric measurement: the binder's N(1)-C(L) has to reach a
    peptide bond with the wrap on. A model that merely reads it is not enough."""
    from proteinhunters.gradients import (
        COMPOSED_FEATURE,
        CYCLIC_RELPOS_FEATURE,
        EF2_FEATURE,
        GRADIENT_MODELS,
    )

    assert CYCLIC_RELPOS_FEATURE == {
        "boltz2",
        "intellifold2",
        "openbind0",
        "opendde",
        "protenix1",
    }
    assert CYCLIC_RELPOS_FEATURE <= set(GRADIENT_MODELS)
    # A separate kernel and a separate trunk: neither reads the wrap.
    assert not (CYCLIC_RELPOS_FEATURE & (COMPOSED_FEATURE | EF2_FEATURE))
    # Measured but not closing.
    for model in ("rosettafold3", "mol1"):
        assert model not in CYCLIC_RELPOS_FEATURE


@pytest.mark.parametrize(
    "model,language_model", [("chai1", "esm2"), ("esmfold2_fast", "esmc")]
)
@pytest.mark.parametrize(
    "layout", ["blob", "selected_multiple", "raw_only", "blob_with_raw"]
)
def test_language_model_dependency_hashes_are_separate_and_refresh_when_changed(
    tmp_path, monkeypatch, model, language_model, layout
):
    import hashlib

    from proteinhunters import gradients

    stub = worker(tmp_path)
    (
        stub.bundle / gradients.WEIGHT_FILES.get(model, model + ".int8.bin.zst")
    ).write_bytes(b"fold")
    if model == "esmfold2_fast":
        (stub.features / "model.idx").write_text(
            "m meta/tokens 2\nm meta/msa_depth 1\n"
        )
    dependency = tmp_path / language_model
    dependency.mkdir()
    blob = dependency / (language_model + ".bin.zst")
    raw = dependency / (blob.name + ".raw")
    if layout != "raw_only":
        blob.write_bytes(b"first LM")
        raw.mkdir()
        (raw / "shard").write_bytes(b"raw tensor")
    if layout in ("raw_only", "blob_with_raw"):
        (dependency / "model.idx").write_text("t embed/weights 0 2\n")
        (dependency / "model.bin").write_bytes(
            np.array([1.0, 2.0], dtype="<f4").tobytes()
        )
    if layout == "selected_multiple":
        (dependency / "other.bin.zst").write_bytes(b"unselected blob")
        (dependency / ".source").write_text(
            "https://example.invalid/" + blob.name + "\n"
        )
    observed = []
    original = gradients.sha256

    def digest(path):
        if Path(path).parent == dependency or Path(path).parent == raw:
            observed.append(Path(path))
        return original(path)

    monkeypatch.setattr(gradients, "sha256", digest)

    def session():
        return GradientSession(
            stub.binary,
            stub.bundle,
            stub.features,
            stub.output,
            tokens=2,
            model=model,
            esm_bundle=dependency,
        )

    first = session()
    second = session()
    expected = (
        {
            name: hashlib.sha256((dependency / name).read_bytes()).hexdigest()
            for name in ("model.idx", "model.bin")
        }
        if layout == "raw_only"
        else {
            blob.name: hashlib.sha256(b"first LM").hexdigest(),
            blob.name + ".raw/shard": hashlib.sha256(b"raw tensor").hexdigest(),
        }
    )
    assert first.provenance["language_model_weight_hashes"] == expected
    assert second.provenance["language_model_weight_hashes"] == expected
    assert len(observed) == 2
    assert not set(expected) & set(first.provenance["weight_hashes"])
    changed = dependency / "model.bin" if layout == "raw_only" else blob
    changed.write_bytes(b"changed language model")
    third = session()
    assert (
        third.provenance["language_model_weight_hashes"][changed.name]
        == hashlib.sha256(b"changed language model").hexdigest()
    )
    assert len(observed) == 3
    assert third.process is None
