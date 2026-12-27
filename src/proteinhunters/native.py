"""Own a native prediction process without importing a model framework."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from threading import RLock

from proteinhunters.model_catalog import (
    COMPANIONS,
    SOFT_MODELS,
    local_checkpoint,
    local_dependencies,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepared_feature_provenance(directory, record, producer_sha256, route):
    """Bind a retained archive to the request and actual producer metadata."""
    from proteinhunters.design_features import FeatureArchive

    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Retained features must not be symbolic links")
    files = sorted(directory.iterdir())
    if any(path.is_symlink() for path in files):
        raise ValueError("Retained features must not be symbolic links")
    archive = FeatureArchive(directory)
    metadata = {
        name: value for name, (kind, value) in archive.entries.items() if kind == "m"
    }
    return {
        "directory": str(directory),
        "feature_digests": archive.source_hashes,
        "files_sha256": {path.name: sha256(path) for path in files if path.is_file()},
        "metadata": metadata,
        "featurizer_argv": json.loads((directory / "featurizer_argv.json").read_text()),
        "input_sha256": record["input_sha256"],
        "producer_binary_sha256": producer_sha256,
        "route": route,
    }


def ef2_alignments(document):
    """Bridge inline unpaired MSAs to native EF2's per-protein A3M interface."""
    alignments = []
    for entity in document["sequences"]:
        protein = entity.get("protein")
        if protein is None:
            continue
        if protein.get("templates"):
            raise ValueError("ESMFold2 does not support templates")
        if protein.get("pairedMsa") or protein.get("pairedMsaPath"):
            raise ValueError("ESMFold2 paired MSA integration is unavailable")
        if protein.get("unpairedMsaPath"):
            raise ValueError(
                "ESMFold2 requires inline unpairedMsa, not an external MSA path"
            )
        msa = protein.get("unpairedMsa")
        if msa is not None and not isinstance(msa, str):
            raise ValueError("Expected an inline A3M string")
        msa = msa or ">query\n" + protein["sequence"] + "\n"
        copies = len(protein["id"]) if isinstance(protein["id"], list) else 1
        alignments.extend([msa] * copies)
    return alignments


_BARE_NONFINITE = re.compile(r"(?<=[\[,:\s])(-?)(nan|inf|infinity)\b", re.IGNORECASE)


def _load_relaxed(path):
    """Parse a confidences file that may carry C's lowercase `nan`, which is not JSON.

    A model with no nucleic-acid head returns an all-NaN PAE and the writer prints it as
    bare `nan`, so a strict parse dies with JSONDecodeError at some byte offset - which
    says nothing about the cause. Parsing it lets the finite checks below name the real
    fault instead. Only tokens in JSON VALUE position are rewritten, so strings are safe.
    """
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    repaired = _BARE_NONFINITE.sub(
        lambda m: m.group(1) + ("NaN" if m.group(2).lower() == "nan" else "Infinity"),
        text,
    )
    return json.loads(repaired)


def confidence(stem, *, require_ranking=True):
    """Missing or malformed evidence must not become a successful prediction."""
    stem = Path(stem)
    full = _load_relaxed(stem.with_name(stem.name + "_confidences.json"))
    summary = _load_relaxed(stem.with_name(stem.name + "_summary_confidences.json"))
    if full.get("serialization") != "roundtrip-v1":
        raise ValueError(
            "Native confidence precision patch is required; rebuild backend"
        )
    chains = full["token_chain_ids"]
    pae = full["pae"]
    if not chains or any(not isinstance(c, str) or not c for c in chains):
        raise ValueError("Missing token chain identities")
    if len(pae) != len(chains) or any(len(row) != len(chains) for row in pae):
        raise ValueError("PAE shape does not match token identities")
    flat = [float(v) for row in pae for v in row]
    if flat and not any(math.isfinite(v) for v in flat):
        raise ValueError(
            "Every PAE value is non-finite: this model returned no usable "
            "confidences for this job. Seen when a model has no head for the "
            "job it was handed; it is job-specific, not a blanket statement "
            "about the model"
        )
    if any(not math.isfinite(v) or v < 0 for v in flat):
        raise ValueError("Invalid PAE values")
    for key in ("ptm", "mean_plddt") + (("ranking_score",) if require_ranking else ()):
        if not math.isfinite(float(summary[key])):
            raise ValueError(f"Invalid {key}")
    if len(set(chains)) > 1 and not math.isfinite(float(summary["iptm"])):
        raise ValueError("Missing complex ipTM")
    return full, summary


def job_bytes(job):
    """Raw bytes of a job document, transparently handling the dedup step's `.gz`.

    Retained cycle exports are what make a finished design re-scorable by a second
    assessor without regenerating it. The storage pass gzips them, and every reader that
    opened the plain path silently stopped finding them - which is how a whole
    re-assessment campaign produced `0/45 scored` on all 132 jobs.
    """
    if isinstance(job, bytes):
        return job
    path = Path(job)
    if path.is_file():
        return path.read_bytes()
    packed = path.with_name(path.name + ".gz")
    if packed.is_file():
        import gzip

        with gzip.open(packed, "rb") as handle:
            return handle.read()
    return path.read_bytes()


def restore_chain_ids(document, structure, full, summary):
    """Restore request labels after native models emit positional A/B/... labels.

    Independent target C may become the second native chain B. Mapping by the
    validated token order preserves its identity for restraints and assessment.
    Coordinates and confidence values are unchanged.
    """
    expected = []
    for entity in document["sequences"]:
        labels = next(iter(entity.values()))["id"]
        expected.extend(labels if isinstance(labels, list) else [labels])
    observed = list(dict.fromkeys(full["token_chain_ids"]))
    if len(observed) != len(expected) or len(set(expected)) != len(expected):
        raise ValueError("Native prediction changed the requested chain count")
    if observed == expected:
        return structure, {}
    import gemmi

    mapping = dict(zip(observed, expected))
    model = gemmi.read_structure(str(structure))
    if len(model) != 1 or {chain.name for chain in model[0]} != set(observed):
        raise ValueError("Structure and confidence chain identities disagree")
    # Assign every name from its original value, avoiding cascaded substitutions.
    for chain in model[0]:
        label = mapping[chain.name]
        chain.name = label
        for residue in chain:
            residue.subchain = label
    model.setup_entities()
    destination = structure.with_suffix(".cif")
    temporary = destination.with_name(destination.stem + ".chains.cif")
    model.make_mmcif_document().write_file(str(temporary))
    temporary.replace(destination)
    if structure != destination:
        structure.unlink()
    for data, keys in (
        (full, ("token_chain_ids", "atom_chain_ids")),
        (summary, ("chain_ids",)),
    ):
        for key in keys:
            if key in data:
                data[key] = [mapping.get(label, label) for label in data[key]]
    return destination, mapping


def discard_confidence_arrays(stem):
    """Delete the big per-token arrays now that `confidence` has parsed them.

    `<stem>_confidences.json` is a native->python handoff: two NxN matrices plus per-atom
    pLDDT, ~96% of it matrices. confidence() above is its only reader and runs in-process
    immediately after the fold, so once the scalars exist the file is dead weight - 30 GB
    across this project's campaigns. The small summary file is kept.

    Set PH_KEEP_CONFIDENCES=1 to retain them for debugging.
    """
    if os.environ.get("PH_KEEP_CONFIDENCES"):
        return
    with contextlib.suppress(OSError, ValueError):
        Path(stem).with_name(Path(stem).name + "_confidences.json").unlink()


def job_tail(path, limit=2000):
    """What a served fold printed before it died (serveJobs dup2s onto <id>.log)."""
    try:
        text = Path(path).read_text(errors="replace").strip()
    except FileNotFoundError:
        return "<no job log: the fold died before writing one>"
    except Exception as error:
        return f"<job log unreadable: {error}>"
    return text[-limit:] if text else "<job log empty>"


class NativeSession:
    """One resident cf-af3 server, with explicit budgets and a bounded lifetime.

    This primitive is not yet the complete compatible workflow API. No external
    alignment service is invoked and no framework fallback exists.
    """

    def __init__(
        self, binary, weights_root, model, *, timeout=600, environment=None, exact=False
    ):
        self.binary = Path(binary).resolve()

        self.exact = bool(exact)
        self.weights_root = Path(weights_root).resolve()
        self.native_model, weights, weight_source = local_checkpoint(
            self.weights_root, model
        )
        self.is_ef2 = model in COMPANIONS
        self.fold_weights = weights.parent
        dependencies = local_dependencies(self.weights_root, model)
        self.language_model_weights = (
            dependencies[0][1].parent if dependencies else None
        )
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise FileNotFoundError(f"No executable native predictor: {self.binary}")
        if not weights.is_file() or weights.stat().st_size == 0:
            raise FileNotFoundError(f"Missing native weights: {weights}")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
        self.model, self.timeout = model, timeout
        self.environment = dict(os.environ if environment is None else environment)
        self.identity = {
            "binary": str(self.binary),
            "binary_sha256": sha256(self.binary),
            "model": model,
            "native_model": self.native_model,
            "exact": self.exact,
            "weights": str(weights),
            "weights_sha256": sha256(weights),
            "weights_source": weight_source,
            "cuda_visible_devices": self.environment.get("CUDA_VISIBLE_DEVICES"),
        }

        raw = weights.with_name(weights.name + ".raw")
        self.identity["weight_files_sha256"] = {
            weights.name: self.identity["weights_sha256"]
        }
        if self.is_ef2:
            companion = weights.parent / COMPANIONS[model]
            self.identity["weight_files_sha256"][companion.name] = sha256(companion)
        if raw.is_dir():
            self.identity["weight_files_sha256"].update(
                {
                    str(p.relative_to(weights.parent)): sha256(p)
                    for p in sorted(raw.rglob("*"))
                    if p.is_file()
                }
            )
        self.identity["dependencies"] = []
        for name, blob, source in dependencies:
            files = {blob.name: sha256(blob)}
            cache = blob.with_name(blob.name + ".raw")
            if cache.is_dir():
                files.update(
                    {
                        str(p.relative_to(blob.parent)): sha256(p)
                        for p in sorted(cache.rglob("*"))
                        if p.is_file()
                    }
                )
            self.identity["dependencies"].append(
                {
                    "name": name,
                    "weights": str(blob),
                    "weights_source": source,
                    "weight_files_sha256": files,
                }
            )
        self.process = None
        self.directory = None
        self.closed = False
        self._lifecycle_lock = RLock()

    def start(self):
        with self._lifecycle_lock:
            if self.closed:
                raise RuntimeError("Native session is closed")
            if self.process is not None:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"Native server exited (exit {self.process.returncode}): "
                        + self.server_tail()
                    )
                return self
            self.directory = tempfile.TemporaryDirectory(prefix="ph-native-")
            self.root = Path(self.directory.name)
            self.server = self.root / "server"
            if self.is_ef2:
                self.server.mkdir()
            self.log_path = self.root / "server.log"
            self.log = self.log_path.open("wb")
            try:
                command = [
                    str(self.binary),
                    "--model=" + self.native_model,
                    "--weights=" + str(self.fold_weights),
                    "--serve=" + str(self.server),
                ]
                if self.language_model_weights is not None:
                    dependency_flag = (
                        "--esmc-weights=" if self.is_ef2 else "--esm-weights="
                    )
                    command.append(dependency_flag + str(self.language_model_weights))
                if self.exact:
                    command.append("--exact")
                self.identity["server_argv"] = command
                self.process = subprocess.Popen(
                    command,
                    env=self.environment,
                    stdout=self.log,
                    stderr=subprocess.STDOUT,
                )
                deadline = time.monotonic() + self.timeout
                while "serving " not in self.log_path.read_text(errors="replace"):
                    if self.process.poll() is not None:
                        raise RuntimeError(
                            "Native startup failed: "
                            + self.log_path.read_text(errors="replace")[-4000:]
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Native startup timed out")
                    time.sleep(0.02)
            except BaseException:
                self.close()
                raise
            return self

    def predict(
        self,
        job,
        output,
        *,
        seed,
        recycles,
        steps,
        samples,
        update="exponential",
        schedule="geometric",
        soft_input=None,
        structural_template=None,
        partial_diffusion=None,
        retain_features=None,
    ):
        if any(type(v) is not int for v in (seed, recycles, steps, samples)):
            raise ValueError("Prediction budgets and seed must be integers")
        if seed < 0 or recycles < 0 or steps < 1 or samples < 1:
            raise ValueError("Invalid prediction budget")
        if self.is_ef2 and samples != 1:
            raise ValueError("ESMFold2 requires one sample per prediction request")
        if update not in ("exponential", "euler") or schedule not in (
            "geometric",
            "karras",
        ):
            raise ValueError("Unsupported sampler")

        if retain_features is None:
            retain_features = (
                self.environment.get("PROTEINHUNTERS_RETAIN_FEATURES") == "1"
            )
        if type(retain_features) is not bool:
            raise ValueError("retain_features must be a boolean or None")

        raw = job_bytes(job)
        document = json.loads(raw)
        if not isinstance(document, dict) or not document.get("sequences"):
            raise ValueError("Expected an AF3 job with sequences")
        if self.is_ef2 and structural_template is not None:
            raise ValueError("ESMFold2 does not support structural templates")
        if self.is_ef2 and partial_diffusion is not None:
            raise ValueError("ESMFold2 does not support partial diffusion")
        if partial_diffusion is not None:
            pt = float(partial_diffusion["t"])
            if not (0.0 < pt <= 1.0):
                raise ValueError(f"partial_diffusion t must be in (0, 1], got {pt}")
        alignments = ef2_alignments(document) if self.is_ef2 else []
        soft_text = None
        soft_base_substitutions = []
        requested_input_sha256 = hashlib.sha256(raw).hexdigest()
        if soft_input is not None:
            if self.model not in SOFT_MODELS:
                raise ValueError(
                    "Soft native inputs require an integrated AF3-family model without a language-model tower"
                )
            from proteinhunters.soft_input import serialize

            binder = document["sequences"][0].get("protein", {})
            if binder.get("id") != "A":
                raise ValueError("Soft input requires protein binder A")
            soft_text = serialize(
                soft_input["probabilities"], soft_input["mask"], len(binder["sequence"])
            )
            if self.model == "rosettafold3":
                from proteinhunters.initialization import AA20

                sequence = list(binder["sequence"])
                for position, (amino_acid, line) in enumerate(
                    zip(sequence, soft_text.splitlines()[1:])
                ):
                    if amino_acid != "X":
                        continue
                    active, *probabilities = line.split()
                    if active != "1":
                        raise ValueError(
                            "RF3 soft input has an unmasked unknown binder residue"
                        )
                    sequence[position] = AA20[
                        max(range(20), key=lambda i: float(probabilities[i]))
                    ]
                    soft_base_substitutions.append(position + 1)
                if soft_base_substitutions:
                    binder["sequence"] = "".join(sequence)
                    raw = json.dumps(document).encode()
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        source = output / "prediction_input.json"
        source.write_bytes(raw)
        template_arguments, template_metadata = [], None
        if structural_template is not None:
            from proteinhunters.template_conditioning import prepare_structural_template

            template_arguments, template_metadata = prepare_structural_template(
                document, structural_template, output
            )
            (output / "structural-template-source.cif").write_text(
                structural_template["mmcif"]
            )
        partial_arguments, partial_metadata = [], None
        if partial_diffusion is not None and float(partial_diffusion["t"]) < 1.0:
            from proteinhunters.partial_diffusion import write_partial_diffusion_coords

            partial_coords_path = output / "partial_coords.txt"
            partial_metadata = write_partial_diffusion_coords(
                document, partial_diffusion["structure"], partial_coords_path
            )
            partial_metadata["t"] = float(partial_diffusion["t"])
            partial_arguments = [
                f"--partial-diffusion-t={partial_metadata['t']:g}",
                "--partial-diffusion-coords=" + str(partial_coords_path),
            ]
        try:
            self.start()
        except BaseException as error:
            (output / "native.json").write_text(
                json.dumps(
                    {
                        **self.identity,
                        "status": "failed",
                        "stage": "startup",
                        "error": f"{type(error).__name__}: {error}",
                    },
                    indent=2,
                )
                + "\n"
            )
            raise
        structure = output / ("model.pdb" if self.is_ef2 else "model.cif")
        command = [
            str(self.binary),
            "--server=" + str(self.server),
            "--model=" + self.native_model,
            "--weights-dir=" + str(self.weights_root),
            "--job=" + str(source),
            "--out=" + str(structure),
            f"--seed={seed}",
            f"--steps={steps}",
            "--update=" + update,
            "--schedule=" + schedule,
        ]
        command += (
            [f"--passes={recycles + 1}"]
            if self.is_ef2
            else [f"--recycles={recycles}", f"--samples={samples}"]
        )
        command += template_arguments
        command += partial_arguments
        if retain_features and not self.is_ef2:
            command.append("--save-input=" + str(output / "prepared_features"))
        alignment_hashes = []
        if alignments:
            paths = []
            for index, msa in enumerate(alignments):
                path = output / f"protein-{index}.a3m"
                path.write_text(msa)
                paths.append(str(path))
                alignment_hashes.append(hashlib.sha256(msa.encode()).hexdigest())
            command.append("--a3m=" + ",".join(paths))
        soft_hash = None
        if soft_text is not None:
            soft_path = output / "soft_sequence.txt"
            soft_path.write_text(soft_text)
            soft_hash = hashlib.sha256(soft_text.encode()).hexdigest()
            command.append("--soft-sequence=" + str(soft_path))
        record = dict(
            self.identity,
            status="running",
            argv=command,
            input_sha256=hashlib.sha256(raw).hexdigest(),
            seed=seed,
            recycles=recycles,
            steps=steps,
            samples=samples,
            update=update,
            schedule=schedule,
            soft_input_sha256=soft_hash,
            retain_features=retain_features,
        )
        if soft_base_substitutions:
            record["requested_input_sha256"] = requested_input_sha256
            record["soft_base_substitutions"] = soft_base_substitutions
        if template_metadata is not None:
            record["structural_template"] = template_metadata
        if partial_metadata is not None:
            record["partial_diffusion"] = partial_metadata
        if self.is_ef2:
            record["alignment_sha256"] = alignment_hashes
        status = output / "native.json"
        status.write_text(json.dumps(record, indent=2) + "\n")
        saved_features = output / "prepared_features"
        snapshot_preexisted = retain_features and (
            saved_features.exists() or saved_features.is_symlink()
        )
        start = time.perf_counter()
        try:
            with (output / "native.log").open("x") as log:
                if self.is_ef2:
                    self._ef2_request(command, output, log, record)
                else:
                    subprocess.run(
                        command,
                        env=self.environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=self.timeout,
                    )
            if retain_features and not self.is_ef2:
                record["prepared_features"] = prepared_feature_provenance(
                    output / "prepared_features",
                    record,
                    self.identity["binary_sha256"],
                    "native-server-client",
                )
            if not structure.is_file() or structure.stat().st_size == 0:
                raise ValueError("Native prediction produced no structure")
            full, summary = confidence(
                structure.with_suffix(""), require_ranking=not self.is_ef2
            )
            original_structure = structure
            structure, chain_mapping = restore_chain_ids(
                document, structure, full, summary
            )
            if chain_mapping:
                record["chain_identity_mapping"] = chain_mapping
                for suffix, data in (
                    ("_confidences.json", full),
                    ("_summary_confidences.json", summary),
                ):
                    original_structure.with_name(
                        original_structure.stem + suffix
                    ).write_text(json.dumps(data) + "\n")
            discard_confidence_arrays(structure.with_suffix(""))
            record.update(status="completed", structure_sha256=sha256(structure))
        except BaseException as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")

            self.close()
            raise
        finally:
            if (
                retain_features
                and not self.is_ef2
                and not snapshot_preexisted
                and "prepared_features" not in record
                and (saved_features / "featurizer_argv.json").is_file()
            ):
                try:
                    record["prepared_features"] = prepared_feature_provenance(
                        saved_features,
                        record,
                        self.identity["binary_sha256"],
                        "native-server-client",
                    )
                except Exception as error:
                    record["feature_retention_error"] = (
                        f"{type(error).__name__}: {error}"
                    )
            record["client_seconds"] = time.perf_counter() - start
            status.write_text(json.dumps(record, indent=2) + "\n")
        return {
            "structure": structure,
            "confidence": full,
            "summary": summary,
            "provenance": record,
        }

    def server_tail(self, limit=2000):
        """The resident server's own last words.

        Its log lives in a TemporaryDirectory that `close()` removes, and `close()` runs
        on the way out of a failed prediction - so without reading it HERE, at the moment
        the crash is noticed, the only thing that reaches the caller is "the server
        exited", which names neither the job nor the fault. Two targets failed every
        attempt with exactly that message and nothing else.
        """
        # A flush that fails must not cost us the log we are trying to report.
        with contextlib.suppress(Exception):
            self.log.flush()
        try:
            text = self.log_path.read_text(errors="replace").strip()
        except Exception as error:
            return f"<server log unreadable: {error}>"
        return text[-limit:] if text else "<server log empty>"

    def _ef2_request(self, command, output, log, record):
        """Submit prepared features to EF2's native resident queue."""
        featurizer = self.binary.parent / "cpp/featurise/ef2-featurise"
        if not featurizer.is_file():
            raise FileNotFoundError(f"Missing ESMFold2 featurizer: {featurizer}")
        record["featurizer_sha256"] = sha256(featurizer)
        with tempfile.TemporaryDirectory(prefix="ph-ef2-input-") as temporary:
            prepared = Path(temporary) / "input"
            feature_command = [
                str(featurizer),
                str(prepared),
                "--fold-bundle=" + str(self.fold_weights),
            ]
            feature_command += [
                a for a in command[1:] if a.startswith(("--job=", "--a3m=", "--seed="))
            ]
            record["featurizer_argv"] = feature_command
            subprocess.run(
                feature_command,
                env=self.environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=self.timeout,
            )
            if record.get("retain_features", False):
                saved = output / "prepared_features"
                shutil.copytree(prepared, saved)
                saved.chmod(0o700)
                with (saved / "featurizer_argv.json").open("x") as manifest:
                    json.dump(feature_command, manifest)
                    manifest.write("\n")
                record["prepared_features"] = prepared_feature_provenance(
                    saved,
                    record,
                    record["featurizer_sha256"],
                    "python-ef2-server-client",
                )
            flags = [
                a
                for a in command[1:]
                if a.startswith(
                    (
                        "--out=",
                        "--seed=",
                        "--steps=",
                        "--passes=",
                        "--update=",
                        "--schedule=",
                    )
                )
            ]
            request = self.server / uuid.uuid4().hex
            pending = request.with_suffix(".tmp")
            pending.write_text(str(prepared) + "\n" + "\n".join(flags) + "\n")
            pending.rename(request.with_suffix(".job"))
            deadline = time.monotonic() + self.timeout
            done = request.with_suffix(".done")
            while not done.exists():
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "Native ESMFold2 server exited during prediction "
                        f"(exit {self.process.returncode}): "
                        + job_tail(request.with_suffix(".log"))
                        + " [server start-up: "
                        + self.server_tail(600)
                        + "]"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Native ESMFold2 prediction timed out: "
                        + job_tail(request.with_suffix(".log"))
                    )
                time.sleep(0.01)
            native_log = request.with_suffix(".log")
            if native_log.exists():
                log.write(native_log.read_text(errors="replace"))
                native_log.unlink()
            code = int(done.read_text().strip())
            done.unlink()
            if code:
                raise RuntimeError(
                    f"Native ESMFold2 prediction failed with exit code {code}"
                )

    def close(self):
        with self._lifecycle_lock:
            self.closed = True
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if hasattr(self, "log"):
                self.log.close()
            if self.directory is not None:
                self.directory.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
