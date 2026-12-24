"""Explicit MPNN subprocess adapter; no model-framework imports in the parent."""

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import gemmi

from proteinhunters.initialization import AA20
from proteinhunters.native import sha256

CHECKPOINTS = {
    "soluble_mpnn": ("soluble_mpnn", "solublempnn_v_48_020.pt"),
    "protein_mpnn": ("protein_mpnn", "proteinmpnn_v_48_020.pt"),
    "ligand_mpnn": ("ligand_mpnn", "ligandmpnn_v_32_010_25.pt"),
    "abmpnn": ("protein_mpnn", "abmpnn.pt"),
}


def fasta_records(path):
    records, current = [], []
    header = ""
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if current:
                records.append((header, "".join(current)))
                current = []
            header = line[1:]
        elif line.strip():
            current.append(line.strip())
    if current:
        records.append((header, "".join(current)))
    return records


def fasta_sequences(path):
    return [sequence for _, sequence in fasta_records(path)]


def interface_residues(structure, *, cutoff=4.0, binder_chain="A"):
    """Binder residues with any atom within `cutoff` A of any atom of another chain.

    BoltzDesign's rule (boltzdesign/ligandmpnn_utils.py, fix_interface): the contact
    residues are held at their current identity so MPNN redesigns only the scaffold.
    Returns {binder index: one-letter code}, indexed over CA-bearing residues to match
    `redesign`'s `fixed`.
    """
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Invalid interface cutoff")
    st = gemmi.read_structure(str(structure))
    st.setup_entities()
    model = st[0]
    binder = [r for r in model[binder_chain] if any(a.name == "CA" for a in r)]
    if not binder or len(model) < 2:
        return {}
    binder_idx = next(i for i, c in enumerate(model) if c.name == binder_chain)
    search = gemmi.NeighborSearch(st, cutoff).populate()
    contacts = {}
    for index, residue in enumerate(binder):
        for atom in residue:
            if any(
                mark.chain_idx != binder_idx
                for mark in search.find_atoms(atom.pos, "\0", radius=cutoff)
            ):
                code = gemmi.find_tabulated_residue(
                    residue.name
                ).one_letter_code.upper()
                if code in AA20:
                    contacts[index] = code
                break
    return contacts


def _unk_to_gly(text):
    "UNK->GLY in the residue-name column only (PDB cols 18-20)."
    out = []
    for line in text.split("\n"):
        if line.startswith(("ATOM", "HETATM")) and line[17:20] == "UNK":
            line = line[:17] + "GLY" + line[20:]
        out.append(line)
    return "\n".join(out)


def redesign(
    structure,
    output,
    *,
    python,
    entrypoint,
    model_type,
    seed,
    samples,
    temperature=0.1,
    omit="C",
    bias="",
    fixed=None,
    timeout=600,
    environment=None,
    worker=None,
    retention="standard",
    native_worker=None,
    candidate_draws=None,
):
    """Preserve checkpoint, UNK→GLY preparation and batched sampling semantics."""
    if retention not in ("standard", "debug"):
        raise ValueError("Unknown MPNN retention policy")
    if model_type not in CHECKPOINTS:
        raise ValueError("Unknown MPNN model type")
    if type(seed) is not int or seed < 0 or type(samples) is not int or samples < 1:
        raise ValueError("Invalid MPNN seed/sample count")
    draws = samples if candidate_draws is None else candidate_draws
    if type(draws) is not int or draws < samples:
        raise ValueError("MPNN draw count must be at least the refold count")
    rank = draws > samples
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid MPNN temperature")
    architecture, checkpoint_name = CHECKPOINTS[model_type]
    use_native = (
        native_worker is not None
        and native_worker.supports(architecture, checkpoint_name)
        and (not rank or native_worker.supports_scored_sampling)
    )
    entrypoint = None if entrypoint is None else Path(entrypoint).resolve()
    checkpoint = (
        None
        if entrypoint is None
        else entrypoint.parent / "model_params" / checkpoint_name
    )
    if not use_native and (
        entrypoint is None or not entrypoint.is_file() or not checkpoint.is_file()
    ):
        raise FileNotFoundError("MPNN entrypoint or selected checkpoint is missing")
    st = gemmi.read_structure(str(structure))
    if len(st) != 1 or not len(st[0]) or st[0][0].name != "A":
        raise ValueError("Expected binder chain A first in one structure model")
    binder = [r for r in st[0]["A"] if any(a.name == "CA" for a in r)]
    if not binder:
        raise ValueError("No binder backbone")
    fixed = dict(fixed or {})
    for index, aa in fixed.items():
        if type(index) is not int or not 0 <= index < len(binder) or aa not in AA20:
            raise ValueError("Invalid fixed residue identity")
        if gemmi.find_tabulated_residue(binder[index].name).one_letter_code != aa:
            raise ValueError("Fixed residue does not match the input structure")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    pdb = output / "input.pdb"

    pdb_bytes = _unk_to_gly(st.make_pdb_string()).encode()
    pdb.write_bytes(pdb_bytes)
    command = (
        []
        if use_native
        else [
            str(python),
            str(entrypoint),
            "--seed",
            str(seed),
            "--pdb_path",
            str(pdb),
            "--out_folder",
            str(output),
            "--model_type",
            architecture,
            "--checkpoint_" + architecture,
            str(checkpoint),
            "--temperature",
            str(temperature),
            "--batch_size",
            str(draws),
            "--chains_to_design",
            "A",
        ]
    )
    if omit and not use_native:
        command.extend(["--omit_AA", omit])
    if bias and not use_native:
        command.extend(["--bias_AA", bias])
    if fixed and not use_native:
        command.extend(
            ["--fixed_residues", " ".join(f"A{binder[i].seqid}" for i in sorted(fixed))]
        )
    record = {
        "status": "running",
        "model_type": model_type,
        "architecture": architecture,
        "argv": command,
        "seed": seed,
        "samples": samples,
        "temperature": temperature,
        "fixed_identities": fixed,
        "input_sha256": sha256(structure),
        "prepared_pdb_sha256": hashlib.sha256(pdb_bytes).hexdigest(),
        "entrypoint_sha256": None if use_native else sha256(entrypoint),
        "checkpoint_sha256": None if use_native or worker else sha256(checkpoint),
        "mpnn_source_hashes": None
        if use_native or worker
        else {p.name: sha256(p) for p in sorted(entrypoint.parent.glob("*.py"))},
        "retention": retention,
        "backbone_write_policy": "suppressed"
        if worker and retention == "standard"
        else "upstream",
        "worker_policy": "resident model with constructor RNG replay"
        if worker
        else "subprocess per batch",
    }
    status = output / "redesign.json"
    status.write_text(json.dumps(record, indent=2) + "\n")

    def select(binders, confidences):
        if len(binders) != draws:
            raise ValueError("MPNN returned an unexpected sample count")
        for sequence in binders:
            if len(sequence) != len(binder) or set(sequence) - set(AA20):
                raise ValueError("MPNN returned an invalid binder sequence")
            if any(sequence[i] != aa for i, aa in fixed.items()):
                raise ValueError("MPNN changed a fixed residue")
        if not rank:
            return binders
        if len(confidences) != draws or not all(
            0 <= value <= 1 for value in confidences
        ):
            raise ValueError("MPNN returned invalid sampling confidences")
        by_confidence = sorted(range(draws), key=confidences.__getitem__, reverse=True)
        selected = by_confidence[:samples]
        record.update(
            candidate_draws=draws,
            draw_sequences=binders,
            draw_confidences=confidences,
            selected_draw_indices=selected,
        )
        return [binders[index] for index in selected]

    start = time.perf_counter()
    try:
        env = dict(os.environ if environment is None else environment)

        native = native_worker
        if use_native:
            blob = Path(native.weights_dir) / native.blob_name(checkpoint_name)
            record["argv"] = [native.binary, "--serve", "--weights", str(blob)]
            record["worker_policy"] = "cf-mpnn native CUDA, resident"

            record["native_request"] = {
                "blob": blob.name,
                "blob_sha256": sha256(blob),
                "chains": "A",
                "samples": draws,
                "seed": seed,
                "temperature": temperature,
                "omit": omit,
                "bias": bias,
                "fixed": sorted(fixed),
            }
            raw = native.design(
                pdb,
                chains="A",
                samples=draws,
                seed=seed,
                temperature=temperature,
                omit=omit,
                architecture=architecture,
                checkpoint=checkpoint_name,
                bias=bias,
                fixed=sorted(fixed),
                **({"scored": True} if rank else {}),
            )
            sequences, confidences = map(list, zip(*raw)) if rank and raw else (raw, [])
            binders = select([s[: len(binder)] for s in sequences], confidences)
            record.update(
                status="completed",
                sequences=binders,
                unique_sequences=len(set(binders)),
                fasta_sha256=None,
            )
            record["seconds"] = time.perf_counter() - start
            status.write_text(json.dumps(record, indent=2) + "\n")
            return binders, record
        if worker is None:
            with (output / "redesign.log").open("x") as log:
                subprocess.run(
                    command,
                    env=env,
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
                environment=env,
                skip_backbones=retention == "standard",
            )
            record["checkpoint_sha256"] = reply["checkpoint_hashes"][
                str(checkpoint.resolve())
            ]
            record["mpnn_source_hashes"] = reply["source_hashes"]
            record["checkpoint_io"] = reply["io"]
            record["worker_pid"] = reply["pid"]
            record["model_cache_hits"] = reply.get("model_cache_hits", 0)
            record["model_cache_misses"] = reply.get("model_cache_misses", 0)
        paths = list((output / "seqs").glob("*.fa"))
        if len(paths) != 1:
            raise ValueError("Expected exactly one MPNN FASTA output")
        records = fasta_records(paths[0])[1:]
        confidences = (
            [
                float(header.split("overall_confidence=", 1)[1].split(",", 1)[0])
                for header, _ in records
            ]
            if rank
            else []
        )
        binders = select(
            [s.split(":")[0].split("/")[0] for _, s in records], confidences
        )
        record.update(
            status="completed",
            sequences=binders,
            unique_sequences=len(set(binders)),
            fasta_sha256=sha256(paths[0]),
        )
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["seconds"] = time.perf_counter() - start
        status.write_text(json.dumps(record, indent=2) + "\n")
    return binders, record
