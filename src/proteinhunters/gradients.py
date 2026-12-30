"""Native Boltz2 gradient worker protocol; no model framework imports.

Currently a development interface: explicit MSA/profile modes, fixed-prefix MSA rows,
zero recycles. It must not silently substitute for other hallucination recipes.
"""

import hashlib
import json
import math
import os
import select
import struct
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from proteinhunters.native import sha256

GRADIENT_MODELS = {
    "boltz2": "boltz2",
    "openbind0": "openbind0",
    "opendde": "opendde",
    "intellifold2": "intellifold2",
    "rosettafold3": "rosettafold3",
    "openfold3": "openfold3",
    "protenix1": "protenix1",
    "mol1": "mol1",
    "chai1": "chai1",
    "esmfold2": "esmfold2",
    "esmfold2_fast": "esmfold2_fast",
}

AF3_BREAKS = (2.3125, 21.6875)

SUMMED_FEATURE = frozenset({"boltz2"})

REDUCED_PRECISION_UNVERIFIED = frozenset()
DESIGN_BREAKS = {"rosettafold3": (2.0, 22.0)}
DESIGN_BINS = {
    "boltz2": 64,
    "openbind0": 64,
    "opendde": 96,
    "intellifold2": 64,
    "rosettafold3": 65,
    "openfold3": 64,
    "protenix1": 64,
    "mol1": 64,
    "chai1": 64,
    "esmfold2": 64,
    "esmfold2_fast": 64,
}

EF2_FEATURE = frozenset({"esmfold2", "esmfold2_fast"})

# Models whose gradient worker conditions on the featuriser's bond block
# (batch.bondMatrix, batch.bondOrderMatrix), so a bonded design such as a cyclic
# binder is searched as the macrocycle it claims to be rather than quietly folded
# as a linear chain.
#
# Membership is measured, not assumed. The same 20-residue job was run with and
# without its bondedAtomPairs, and twice with the bond, to separate the bond's
# effect from the model's own run-to-run variation. A model qualifies when the
# bond moves the step-0 loss by at least 0.01 AND by at least ten times that
# model's repeat variation:
#
#   boltz2     0.545 against 0        opendde  1.26 against 1.4e-3
#   mol1       1.21  against 6.8e-3
#
# rosettafold3, chai1 and esmfold2 shift by only 2e-4 to 9e-4. That is
# reproducible but far too small for a cyclisation constraint on a 20-mer: their
# features carry the bond without the trunk acting on it. openbind0,
# intellifold2 and esmfold2_fast reproduce the linear loss exactly. All six are
# absent, so a bonded job names them rather than folding it linear.
BONDED_FEATURE = frozenset({"boltz2", "mol1", "opendde"})

WEIGHT_FILES = {
    "esmfold2": "esmfold2.bin.zst",
    "esmfold2_fast": "esmfold2_fast.bin.zst",
}


def design_bin_centers(model, bins=None):
    """Bin centres for `model`'s design distogram, or None where it needs none.

    Only a concatenated-target-feature model takes explicit centres; a summed-feature
    model such as boltz2 derives them natively. The native convention
    (af3/src/trunk.cuh) is `bins - 1` breaks spanning the first and last, with the two
    open-ended bins extended one step before taking midpoints.
    """
    import numpy as np

    if model in SUMMED_FEATURE:
        return None
    if model not in DESIGN_BINS:
        raise ValueError(
            "No design distogram geometry recorded for model: " + str(model)
        )
    count = DESIGN_BINS[model] if bins is None else bins
    edges = np.linspace(*DESIGN_BREAKS.get(model, AF3_BREAKS), count - 1)
    step = edges[1] - edges[0]
    full = np.r_[edges[0] - step, edges, edges[-1] + step]
    return (full[1:] + full[:-1]) / 2


def restraint_bin_centers(model):
    """Explicit centres matching the native loss, including its Boltz2 fallback."""
    centers = design_bin_centers(model)
    if centers is not None:
        return centers
    # design_server.cu derives these when a summed-feature model takes no
    # --design-bin-centers argument. Keep the two open-ended bin extensions.
    return np.asarray(
        [
            (
                (1 if i == 0 else 2 + 20 * (i - 1) / 62)
                + (27 if i == 63 else 2 + 20 * i / 62)
            )
            / 2
            for i in range(64)
        ]
    )


COMPOSED_FEATURE = frozenset({"chai1"})

# Models whose relative positional encoding wraps for a chain marked cyclic, the
# cyclic offset of AfCycDesign: residue 1 sits one step from residue L rather than
# L-1 steps away, so the chain is conditioned as a closed polymer without an
# explicit bond. The native kernel is relativeEncodingK (af3/src/trunk.cuh), which
# the fold path and the gradient worker share, so a cyclic search and its refold
# agree by construction.
#
# Membership is measured by geometry, not by reading the kernel: a 20-residue
# binder was designed with and without the wrap and the backbone closure N(1)-C(L)
# read off the fold. These four close to a peptide bond, against 26-41 A open for
# the same model without it:
#
#   opendde 1.25   openbind0 1.35   intellifold2 1.40   boltz2 1.44
#
# rosettafold3 (4.50 from 13.24) and mol1 (8.24 from 37.12) respond to the wrap
# but do not close, so they are absent. chai1 takes chaiRelativeEncodingK and
# ESMFold2 has its own trunk; neither reads the wrap at all.
CYCLIC_RELPOS_FEATURE = frozenset(
    {"boltz2", "intellifold2", "openbind0", "opendde", "protenix1"}
)

# Models measured to close an N(1)-C(L) macrocycle (< 2.0 A) via covalent
# bondedAtomPairs on the fold path. Combined with CYCLIC_RELPOS_FEATURE, 8 of
# the 11 open models support --cyclic automatically.
CYCLIC_BOND_FEATURE = frozenset(
    {"boltz2", "opendde", "protenix1", "mol1", "esmfold2", "esmfold2_fast"}
)

CYCLIC_MODELS = CYCLIC_RELPOS_FEATURE | CYCLIC_BOND_FEATURE


def cyclic_mechanism(model):
    """Return 'relpos', 'bond', or None for the best verified cyclic mode."""
    if model in CYCLIC_RELPOS_FEATURE:
        return "relpos"
    if model in CYCLIC_BOND_FEATURE:
        return "bond"
    return None


CONCATENATED_FEATURE = (
    frozenset(GRADIENT_MODELS) - SUMMED_FEATURE - COMPOSED_FEATURE - EF2_FEATURE
)

EMPTY_TEMPLATE_RESTYPES = frozenset({0, 21})

PADDED_TEMPLATE_FIELDS = frozenset(
    {"repeat", "aatype", "featuresK", "featuresIdx", "featuresVal"}
)

REAL_TEMPLATE_FIELDS = frozenset(
    {
        "distogramBin",
        "distogramBins",
        "pseudoBetaMask2d",
        "unitVector",
        "backboneMask2d",
    }
)


@lru_cache(maxsize=256)
def _cached_weight_sha256(path, identity):
    digest = sha256(path)
    if _weight_identity(Path(path)) != identity:
        raise ValueError("Language-model weight changed while hashing: " + path)
    return digest


def _weight_identity(path):
    status = path.stat()
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _language_model_weight_hashes(bundle):
    blobs = sorted(bundle.glob("*.bin.zst"))
    if not blobs:
        files = [bundle / "model.idx", bundle / "model.bin"]
    else:
        if len(blobs) > 1 and (bundle / ".source").is_file():
            named = (bundle / ".source").read_text().strip().rsplit("/", 1)[-1]
            blobs = [blob for blob in blobs if blob.name == named]
        if len(blobs) != 1:
            raise ValueError(
                "Language-model bundle requires one selected weight blob: "
                + str(bundle)
            )
        blob = blobs[0]
        files = [blob]
        raw = blob.with_name(blob.name + ".raw")
        if raw.is_dir():
            files += sorted(path for path in raw.rglob("*") if path.is_file())
    hashes = {}
    for path in files:
        if not path.is_file():
            raise ValueError("Missing language-model weight: " + str(path))
        identity = _weight_identity(path)
        if not identity[2]:
            raise ValueError("Missing or empty language-model weight: " + str(path))
        hashes[str(path.relative_to(bundle))] = _cached_weight_sha256(
            str(path.resolve()), identity
        )
    return hashes


class GradientSession:
    def __init__(
        self,
        binary,
        bundle,
        features,
        output,
        *,
        tokens,
        environment=None,
        timeout=600,
        cuda_graph=True,
        msa_mode="detached",
        profile_mode="frozen",
        model="boltz2",
        bin_centers=None,
        linear_weights=None,
        distance_restraints=None,
        diagnose_no_templates=False,
        diagnose_no_template_stack=False,
        tf32=False,
        bf16=False,
        recycles=0,
        detach_recycle_state=False,
        activation_cache_mb=0,
        esm_bundle=None,
        vocab_offset=0,
        vocab_size=20,
    ):
        if model not in GRADIENT_MODELS:
            raise ValueError(
                "Sequence-gradient model integration unavailable: " + str(model)
            )

        ef2 = model in EF2_FEATURE
        if ef2 and esm_bundle is None:
            raise ValueError("ESMFold2 needs its ESM-C tower bundle (esm_bundle)")
        self.model = model

        self.diagnose_no_templates = bool(diagnose_no_templates)
        self.diagnose_no_template_stack = bool(diagnose_no_template_stack)

        self.tf32, self.bf16 = bool(tf32), bool(bf16)

        if int(recycles) < 0:
            raise ValueError("recycles must be non-negative")
        self.recycles = int(recycles)
        self.detach_recycle_state = bool(detach_recycle_state)
        if activation_cache_mb == "auto":
            self.activation_cache_mb = 0 if (ef2 or self.recycles) else "auto"
        elif type(activation_cache_mb) is not int or activation_cache_mb < 0:
            raise ValueError(
                "activation_cache_mb must be 'auto' or a nonnegative integer"
            )
        elif activation_cache_mb and (ef2 or self.recycles):
            raise ValueError("Activation reuse requires a zero-recycle all-atom model")
        else:
            self.activation_cache_mb = activation_cache_mb
        self.vocab_offset = int(vocab_offset)
        self.vocab_size = int(vocab_size)

        self.esm_bundle = None if esm_bundle is None else Path(esm_bundle).resolve()
        self.linear_weights = (
            None if linear_weights is None else Path(linear_weights).resolve()
        )
        self.distance_restraints = (
            None if distance_restraints is None else Path(distance_restraints).resolve()
        )
        if self.distance_restraints is not None:
            if (
                not self.distance_restraints.is_file()
                or self.distance_restraints.stat().st_size == 0
            ):
                raise ValueError("Missing or empty native distance restraints")
            if self.linear_weights is not None:
                raise ValueError(
                    "Distance restraints cannot be combined with the diagnostic linear objective"
                )
        if self.linear_weights is not None and not self.linear_weights.is_file():
            raise ValueError(
                "Missing design linear weights: " + str(self.linear_weights)
            )
        self.bin_centers = None
        if bin_centers is not None:
            centers = np.asarray(bin_centers, dtype=np.float64)
            if (
                centers.ndim != 1
                or centers.size < 2
                or not np.isfinite(centers).all()
                or np.any(np.diff(centers) <= 0)
            ):
                raise ValueError(
                    "Expected finite increasing design bin centers; the worker "
                    "checks the count against the model's distogram head"
                )
            self.bin_centers = centers.copy()
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Positive token count required")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Positive finite timeout required")
        self.msa_modes = {
            "legacy": 0,
            "detached": 1,
            "integer_query": 2,
            "boltzdesign": 2,
            "query_only": 3,
            "query_grad": 4,
        }
        self.profile_modes = {
            "frozen": 0,
            "position_grad": 1,
            "mean": 2,
            "position": 3,
            "zero": 4,
            "argmax": 5,
            "argmax_grad": 6,
        }
        if msa_mode not in self.msa_modes or profile_mode not in self.profile_modes:
            raise ValueError("Unknown native design conditioning mode")

        if ef2 and msa_mode not in ("detached", "query_only", "query_grad"):
            raise ValueError(
                "ESMFold2 supports detached, query_only and query_grad MSA modes"
            )
        if model == "esmfold2_fast" and msa_mode != "detached":
            raise ValueError("ESMFold2 Fast has no query MSA encoder; use detached")

        if profile_mode == "mean" and msa_mode not in ("integer_query", "boltzdesign"):
            raise ValueError(
                "Profile mode 'mean' requires MSA mode 'integer_query'; paired "
                f"with {msa_mode!r} the gradient is wrong by about 1e-1"
            )
        # Existing native workers use the historical spelling for this mode.
        self.msa_mode = "boltzdesign" if msa_mode == "integer_query" else msa_mode
        self.profile_mode = profile_mode
        self.n, self.timeout = tokens, timeout
        self.binary, self.bundle, self.features = (
            Path(p).resolve() for p in (binary, bundle, features)
        )
        self.output = Path(output).resolve()
        self.environment = dict(os.environ if environment is None else environment)
        self.cuda_graph = cuda_graph
        self.process = None
        self.closed = False
        self.protocol_version = None
        inputs = [self.features / "model.idx", self.features / "model.bin"]

        weight_name = os.environ.get("PH_WEIGHT_FILE") or WEIGHT_FILES.get(
            model, GRADIENT_MODELS[model] + ".int8.bin.zst"
        )
        weights = [self.bundle / weight_name]
        raw = self.bundle / (weight_name + ".raw")
        if raw.is_dir():
            weights += sorted(p for p in raw.rglob("*") if p.is_file())
        for path in [self.binary, *inputs, *weights]:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty native input: {path}")
        metadata = {}
        for line in inputs[0].read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == "m":
                if len(fields) != 3 or fields[1] in metadata:
                    raise ValueError("Malformed or duplicate native metadata")
                metadata[fields[1]] = float(fields[2])

        token_key = "meta/tokens" if ef2 else "batch.tokens"
        depth_keys = ("meta/msa_depth",) if ef2 else ("batch.numMsa", "batch.sequences")
        if metadata.get(token_key) != tokens:
            raise ValueError("Gradient prototype requires matching tokens")
        for key in depth_keys:
            value = metadata.get(key, 0)
            if (
                not math.isfinite(value)
                or not 1 <= value <= 2147483647
                or value != int(value)
            ):
                raise ValueError("Positive integral MSA depth and pool size required")
        # The Fast trunk consumes the prepared alignment profile without an MSA
        # encoder. Its native handshake reports one encoder row for that case.
        self.msa_rows = (
            1
            if model == "esmfold2_fast"
            else int(min(metadata[key] for key in depth_keys))
        )
        active_templates = (
            []
            if ef2
            else [
                k[: -len("repeat")]
                for k, v in metadata.items()
                if k.startswith("template.") and k.endswith(".repeat") and v != 0
            ]
        )
        if active_templates:
            if model in SUMMED_FEATURE:
                raise ValueError(
                    "Template gradients are not supported for a "
                    f"summed-target-feature model ({model})"
                )
            from proteinhunters.design_features import FeatureArchive

            archive = FeatureArchive(self.features)
            names = [
                line.split()[1]
                for line in inputs[0].read_text().splitlines()
                if line.strip()
            ]
            for prefix in active_templates:
                carried = {
                    name[len(prefix) :] for name in names if name.startswith(prefix)
                }

                if (
                    metadata.get("template.featureWidth")
                    and "featuresIdx" not in carried
                ):
                    raise ValueError(
                        "A fused template slot must carry its sparse features"
                    )

                supplied = "distogramBin" in carried
                if supplied and not REAL_TEMPLATE_FIELDS <= carried:
                    raise ValueError(
                        "A supplied template slot must carry its whole geometry; this one "
                        f"is missing {sorted(REAL_TEMPLATE_FIELDS - carried)}"
                    )
                allowed = PADDED_TEMPLATE_FIELDS | (
                    REAL_TEMPLATE_FIELDS if supplied else frozenset()
                )
                if not carried <= allowed:
                    raise ValueError(
                        "Unsupported template slot contents; this slot carries "
                        f"{sorted(carried - allowed)}"
                    )

                if "aatype" in carried and not supplied:
                    empty = set(
                        np.unique(
                            archive.tensor(prefix + "aatype", "i", tokens)
                        ).tolist()
                    )
                    if len(empty) != 1 or not empty <= EMPTY_TEMPLATE_RESTYPES:
                        raise ValueError(
                            "Only an empty template slot is supported; its aatype must be one "
                            f"repeated restype in {sorted(EMPTY_TEMPLATE_RESTYPES)}, got "
                            f"{sorted(empty)[:4]}"
                        )
        self.provenance = {
            "model": model,
            "distance_restraints_sha256": None
            if self.distance_restraints is None
            else sha256(self.distance_restraints),
            "design_bin_centers": None
            if self.bin_centers is None
            else self.bin_centers.tolist(),
            "binary_sha256": sha256(self.binary),
            "input_sha256": hashlib.sha256(
                b"".join(p.read_bytes() for p in inputs)
            ).hexdigest(),
            "weight_hashes": {
                str(p.relative_to(self.bundle)): sha256(p) for p in weights
            },
            "scope": model
            + ", fixed-prefix MSA, "
            + (
                f"{int(self.recycles)} design recycle(s), "
                + (
                    "detached recycle state (final-pass backprop)"
                    if self.detach_recycle_state
                    else "full backprop through every pass"
                )
                if self.recycles
                else "zero recycles"
            ),
            "detach_recycle_state": self.detach_recycle_state,
            "msa_requested_rows": int(metadata[depth_keys[0]]),
            "msa_pool_rows": int(metadata[depth_keys[-1]]),
            "msa_rows": self.msa_rows,
            "msa_mode": msa_mode,
            "profile_mode": profile_mode,
            "esm_bundle": None if self.esm_bundle is None else str(self.esm_bundle),
            "language_model_weight_hashes": (
                _language_model_weight_hashes(self.esm_bundle)
                if self.esm_bundle is not None and (ef2 or model == "chai1")
                else {}
            ),
            "tf32": self.tf32,
            "bf16": self.bf16,
            "activation_cache_mb": self.activation_cache_mb,
            "cuda_graph": bool(cuda_graph),
            "cuda_visible_devices": self.environment.get("CUDA_VISIBLE_DEVICES"),
            "evaluations": [],
        }

    def _transfer(self, size=None, payload=None):
        deadline = time.monotonic() + self.timeout
        data = bytearray()
        view = memoryview(payload) if payload is not None else None
        while len(view) if view is not None else len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Gradient worker protocol timeout")
            if view is not None:
                _, ready, _ = select.select([], [self.process.stdin], [], remaining)
                if not ready:
                    raise TimeoutError("Gradient worker input timeout")
                try:
                    count = os.write(self.process.stdin.fileno(), view)
                except BlockingIOError:
                    continue
                if not count:
                    raise RuntimeError("Gradient worker closed input")
                view = view[count:]
            else:
                ready, _, _ = select.select([self.process.stdout], [], [], remaining)
                if not ready:
                    raise TimeoutError("Gradient worker response timeout")
                try:
                    chunk = os.read(self.process.stdout.fileno(), size - len(data))
                except BlockingIOError:
                    continue
                if not chunk:
                    raise RuntimeError(
                        "Incomplete gradient worker response; see worker.log"
                    )
                data.extend(chunk)
        return bytes(data)

    def start(self):
        if self.closed:
            raise RuntimeError("Gradient session is closed")
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError("Gradient worker exited")
            return self
        self.output.mkdir(parents=True, exist_ok=False)
        self.log = (self.output / "worker.log").open("wb")
        family = GRADIENT_MODELS[self.model]
        command = [
            str(self.binary),
            "--family=" + family,
            "--bundle=" + str(self.bundle),
            "--input=" + str(self.features),
            "--design-msa=" + self.msa_mode,
            "--design-profile=" + self.profile_mode,
        ]
        if self.bin_centers is not None:
            centers_path = self.output / "design-bin-centers.txt"
            centers_path.write_text(
                "\n".join(format(v, ".17g") for v in self.bin_centers) + "\n"
            )
            command.append("--design-bin-centers=" + str(centers_path))
        if self.linear_weights is not None:
            command.append("--design-linear-weights=" + str(self.linear_weights))
        if self.distance_restraints is not None:
            command.append("--design-restraints=" + str(self.distance_restraints))
        if self.diagnose_no_templates:
            command.append("--diagnose-no-templates")
        if self.diagnose_no_template_stack:
            command.append("--diagnose-no-template-stack")
        if self.esm_bundle is not None:
            command.append("--esm-bundle=" + str(self.esm_bundle))
        if self.recycles or self.model in EF2_FEATURE:
            command.append(f"--recycles={int(self.recycles)}")
        if self.detach_recycle_state:
            command.append("--detach-recycle-state")
        if self.tf32:
            command.append("--tf32")
        if self.bf16:
            command.append("--bf16")
        if self.activation_cache_mb == "auto":
            command.append("--activation-cache-mb=auto")
        elif self.activation_cache_mb:
            command.append(f"--activation-cache-mb={int(self.activation_cache_mb)}")
        if self.cuda_graph:
            command.append("--cuda-graph")
        if self.vocab_offset != 0 or self.vocab_size != 20:
            command.append(f"--vocab-offset={self.vocab_offset}")
            command.append(f"--vocab-size={self.vocab_size}")
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                env=self.environment,
                bufsize=0,
            )
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            magic, version = struct.unpack("<2I", self._transfer(size=8))
            if (
                magic != 0x50484355
                or version not in (3, 4, 5, 6)
                or (version in (4, 6) and self.model not in EF2_FEATURE)
                or (version == 5 and self.model in EF2_FEATURE)
                or (self.distance_restraints is not None and version not in (5, 6))
            ):
                raise ValueError(
                    "Gradient worker protocol version mismatch; rebuild backend"
                )
            self.protocol_version = version
            self.provenance["protocol_version"] = version
            if struct.unpack("<4I", self._transfer(size=16)) != (
                self.n,
                self.msa_modes[self.msa_mode],
                self.profile_modes[self.profile_mode],
                self.msa_rows,
            ):
                raise ValueError("Gradient worker protocol/token-count mismatch")
            self.provenance["load_seconds"] = time.perf_counter() - started
            self.provenance["status"] = "ready"
        except BaseException as error:
            self.provenance.update(status="failed", error=str(error))
            self.close()
            raise
        return self

    @property
    def supports_feature_refresh(self):
        return self.protocol_version in (4, 6) and not self.closed

    def refresh_features(self, features):
        """Replace a compatible feature batch while retaining model weights.

        False requests a fresh worker for an older protocol or changed tensor layout.
        A protocol error closes the worker rather than leaving a partially used batch.
        """
        if not self.supports_feature_refresh:
            return False
        from proteinhunters.design_features import FeatureArchive

        features = Path(features).resolve()
        archive = FeatureArchive(features)
        previous = FeatureArchive(self.features)
        if archive.metadata("meta/tokens") != self.n:
            raise ValueError("Feature refresh changed token count")
        for key in ("design_mask", "target_mask"):
            if not np.array_equal(
                archive.tensor(key, "i", self.n), previous.tensor(key, "i", self.n)
            ):
                raise ValueError("Feature refresh changed design or target mask")
        encoded = os.fsencode(features)
        if not 0 < len(encoded) <= 1 << 20 or b"\0" in encoded:
            raise ValueError("Invalid feature path")
        digest = hashlib.sha256(
            (features / "model.idx").read_bytes()
            + (features / "model.bin").read_bytes()
        ).hexdigest()
        started = time.perf_counter()
        try:
            self._transfer(payload=struct.pack("<2I", 3, len(encoded)) + encoded)
            status = struct.unpack("<I", self._transfer(size=4))[0]
            if status not in (0, 1):
                raise ValueError("Invalid feature refresh response")
            self.provenance.setdefault("feature_updates", []).append(
                {
                    "input_sha256": digest,
                    "seconds": time.perf_counter() - started,
                    "status": "updated" if status else "restart_required",
                }
            )
            if status:
                self.features = features
            return bool(status)
        except BaseException as error:
            self.provenance.update(status="failed", error=str(error))
            self.close()
            raise

    def evaluate(
        self,
        pseudo,
        *,
        w_inter=1.0,
        w_intra=0.5,
        w_helix=-0.15,
        cutoff_inter=21.0,
        cutoff_intra=14.0,
        topk_inter=2,
        topk_intra=4,
        per_pos=True,
        gradient=True,
    ):
        x = np.asarray(pseudo, dtype="<f4")
        coefficients = [w_inter, w_intra, w_helix, cutoff_inter, cutoff_intra]
        if x.shape != (self.n, 20) or not np.isfinite(x).all():
            raise ValueError("Expected finite tokens-by-20 pseudo sequence")
        if not all(math.isfinite(v) for v in coefficients):
            raise ValueError("Nonfinite loss coefficient")
        if any(type(v) is not int or v < 1 for v in (topk_inter, topk_intra)):
            raise ValueError("Contact counts must be positive integers")
        if not all(1.5 < c <= 27 for c in (cutoff_inter, cutoff_intra)):
            raise ValueError("Cutoff outside native contact bins")
        if type(per_pos) is not bool or type(gradient) is not bool:
            raise ValueError("Gradient and per-position flags must be boolean")
        self.start()
        started = time.perf_counter()
        try:
            payload = (
                struct.pack(
                    "<I5f3i",
                    1 if gradient else 2,
                    *coefficients,
                    topk_inter,
                    topk_intra,
                    int(per_pos),
                )
                + x.tobytes()
            )
            self._transfer(payload=payload)
            loss = struct.unpack("<f", self._transfer(size=4))[0]
            derivative = (
                np.frombuffer(self._transfer(size=self.n * 80), "<f4")
                .reshape(self.n, 20)
                .copy()
                if gradient
                else None
            )
            if not math.isfinite(loss) or (
                gradient and not np.isfinite(derivative).all()
            ):
                raise FloatingPointError("Nonfinite native objective/gradient")
            self.provenance["evaluations"].append(
                {
                    "seconds": time.perf_counter() - started,
                    "gradient": gradient,
                    "loss": loss,
                    "coefficients": coefficients,
                    "topk_inter": topk_inter,
                    "topk_intra": topk_intra,
                    "per_pos": per_pos,
                    "pseudo_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                }
            )
            return loss, derivative
        except BaseException as error:
            self.provenance.update(status="failed", error=str(error))
            self.close()
            raise

    def close(self):
        self.closed = True
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                stream.close()
        if hasattr(self, "log"):
            self.log.close()
            if self.provenance.get("status") != "failed":
                self.provenance["status"] = "closed"
            (self.output / "gradient.json").write_text(
                json.dumps(self.provenance, indent=2) + "\n"
            )

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
