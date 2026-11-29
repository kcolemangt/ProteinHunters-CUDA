"""NAMPNN subprocess adapter for nucleic-acid binders; no model imports in the parent.

NAMPNN is a separate network with its own alphabet, and the protein conventions must not
reach it. Its one-letter codes are lowercase and overlap the protein ones by sight but
not by meaning: ``c`` is cytosine, not cysteine, and ``a`` is adenine, not alanine. So
``omit_AA`` and ``bias_AA`` from the protein path are refused here rather than forwarded,
and chains are joined with ``/`` rather than ``:``.
"""

import json
import math
import os
import subprocess
import time
from pathlib import Path

from proteinhunters.native import sha256
from proteinhunters.redesign import fasta_sequences

CHECKPOINT = "models/design_model/s_19137.pt"

UNKNOWN_RESIDUE = {"dna": ("DN", "DA"), "rna": ("N", "A")}

DNA_OUTPUT = str.maketrans("acgtx", "ACGTN")
RNA_OUTPUT = str.maketrans("bdhuy", "ACGUN")
KINDS = ("dna", "rna")
DNA_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(sequence):
    "The strand that pairs with `sequence`; an unknown base stays unknown."
    return sequence.translate(DNA_COMPLEMENT)[::-1]


def decode(sequence, kind):
    """Translate NAMPNN's alphabet into the nucleic letters a job carries.

    Only the first chain is kept. A DNA binder is a duplex, and NAMPNN designs both
    strands independently, which need not pair; the designed strand is chain A and its
    partner is rebuilt as `reverse_complement` of it rather than taken from the output.
    """
    if kind not in KINDS:
        raise ValueError("Nucleic kind must be dna or rna, not " + str(kind))
    first = sequence.split("/")[0]
    decoded = first.translate(DNA_OUTPUT if kind == "dna" else RNA_OUTPUT)
    expected = set("ACGTN") if kind == "dna" else set("ACGUN")
    unknown = sorted(set(decoded) - expected)
    if not decoded or unknown:
        raise ValueError(f"NAMPNN returned non-{kind} letters: {''.join(unknown)!r}")
    return decoded


def concrete_unknowns(path, destination, kind):
    """Copy a structure with unknown nucleotides rewritten to a concrete base.

    Only the residue name is changed, and only for the unknown base, so coordinates and
    numbering are untouched. The designed sequence replaces these positions anyway; they
    exist solely so NAMPNN sees a residue it will design rather than one it drops.
    """
    import gemmi

    source, target = UNKNOWN_RESIDUE[kind]
    structure = gemmi.read_structure(str(path))
    rewritten = 0
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.name == source:
                    residue.name = target
                    rewritten += 1
    destination = Path(destination)
    if destination.suffix.lower() == ".cif":
        structure.make_mmcif_document().write_file(str(destination))
    else:
        structure.write_pdb(str(destination))
    return rewritten


def redesign_nucleic(
    structure,
    output,
    *,
    python,
    entrypoint,
    kind,
    seed,
    samples,
    chains,
    temperature=0.1,
    timeout=600,
    environment=None,
    retention="standard",
    worker=None,
    native=None,
):
    "Redesign a nucleic binder on a fixed backbone, returning its sequences."
    if kind not in KINDS:
        raise ValueError("Nucleic kind must be dna or rna, not " + str(kind))
    if type(samples) is not int or samples < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Positive sample count and non-negative seed required")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid NAMPNN temperature")
    if retention not in ("standard", "debug"):
        raise ValueError("Unknown retention policy")
    if (
        not isinstance(chains, str)
        or not chains
        or any(not part.strip().isalnum() for part in chains.split(","))
    ):
        raise ValueError(
            'chains must be a comma-separated chain-id string, such as "A,B"'
        )
    use_native = native is not None and native.supports("na_mpnn")
    entrypoint = None if entrypoint is None else Path(entrypoint).absolute()
    checkpoint = None if entrypoint is None else entrypoint.parent.parent / CHECKPOINT
    if not use_native and entrypoint is None:
        raise ValueError("NAMPNN needs an entrypoint or a native NAMPNN checkpoint")
    required = (
        (Path(structure),) if use_native else (entrypoint, checkpoint, Path(structure))
    )
    for path in required:
        if not Path(path).is_file() or not Path(path).stat().st_size:
            raise FileNotFoundError("Missing or empty NAMPNN input: " + str(path))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepared = output / ("binder" + Path(structure).suffix)
    record_rewrites = concrete_unknowns(structure, prepared, kind)
    command = (
        []
        if use_native
        else [
            str(python),
            str(entrypoint),
            "--seed",
            str(seed),
            "--pdb_path",
            str(prepared.resolve()),
            "--out_folder",
            str(output),
            "--mode",
            "design",
            "--model_type",
            "na_mpnn",
            "--temperature",
            str(temperature),
            "--batch_size",
            str(samples),
            "--chains_to_design",
            chains,
            "--checkpoint_na_mpnn",
            str(checkpoint),
        ]
    )

    record = {
        "status": "running",
        "kind": kind,
        "argv": command,
        "seed": seed,
        "chains": chains,
        "samples": samples,
        "temperature": temperature,
        "entrypoint_sha256": None if use_native else sha256(entrypoint),
        "checkpoint_sha256": None if use_native or worker else sha256(checkpoint),
        "structure_sha256": sha256(structure),
        "worker_policy": (
            "cf-mpnn resident"
            if use_native
            else "resident"
            if worker
            else "subprocess per batch"
        ),
        "unknown_residues_made_concrete": record_rewrites,
    }
    status = output / "redesign.json"
    status.write_text(json.dumps(record, indent=2) + "\n")
    started = time.perf_counter()
    try:
        environment = dict(os.environ if environment is None else environment)
        if use_native:
            native_pdb = prepared
            if prepared.suffix.lower() != ".pdb":
                import gemmi

                native_pdb = output / "binder-native.pdb"
                gemmi.read_structure(str(prepared)).write_pdb(str(native_pdb))
            blob = Path(native.weights_dir) / native.blob_name("s_19137.pt")
            record["argv"] = [native.binary, "--serve", "--weights", str(blob)]
            record["native_request"] = {
                "blob": blob.name,
                "blob_sha256": sha256(blob),
                "chains": chains,
                "samples": samples,
                "seed": seed,
                "temperature": temperature,
            }
            records = native.design(
                native_pdb,
                chains=chains,
                samples=samples,
                seed=seed,
                temperature=temperature,
                architecture="na_mpnn",
            )
            if len(records) != samples:
                raise ValueError(
                    f"Expected {samples} NAMPNN sequences, found {len(records)}"
                )
            sequences = [decode(record, kind) for record in records]
            if len({len(s) for s in sequences}) != 1:
                raise ValueError("NAMPNN sequences differ in length")
            record.update(status="completed", sequences=sequences, fasta_sha256=None)
            return sequences, record
        if worker is None:
            with (output / "redesign.log").open("x") as log:
                subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=timeout,
                )
        else:
            reply = worker.execute(
                command,
                output / "redesign.log",
                timeout=timeout,
                environment=environment,
            )
            record["worker"] = {k: reply.get(k) for k in ("pid", "checkpoint_hashes")}
        fasta = sorted((output / "seqs").glob("*.fa"))
        if len(fasta) != 1:
            raise ValueError(f"Expected one NAMPNN FASTA, found {len(fasta)}")

        records = fasta_sequences(fasta[0])[1:]
        if len(records) != samples:
            raise ValueError(
                f"Expected {samples} NAMPNN sequences, found {len(records)}"
            )
        sequences = [decode(record, kind) for record in records]
        if len({len(s) for s in sequences}) != 1:
            raise ValueError("NAMPNN sequences differ in length")
        record.update(
            status="completed", sequences=sequences, fasta_sha256=sha256(fasta[0])
        )
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        status.write_text(json.dumps(record, indent=2) + "\n")
    return sequences, record
