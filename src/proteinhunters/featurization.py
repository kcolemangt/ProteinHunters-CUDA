"""Native hallucination input preparation; complete recipe qualification pending."""

import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from proteinhunters.design_features import (
    FeatureArchive,
    prepare_design_features,
    remove_duplicate_query_rows,
)
from proteinhunters.initialization import AA20
from proteinhunters.native import sha256

DNA_BASES = frozenset("ACGT")
RNA_BASES = frozenset("ACGU")


def design_family(model):
    """The featuriser dialect for a model: its own, never a stand-in."""
    from proteinhunters.model_catalog import MODELS, NATIVE_NAMES

    if model not in MODELS:
        raise ValueError("No native featuriser dialect for model: " + str(model))
    return NATIVE_NAMES.get(model, MODELS[model][0])


def prepare_protein_design(
    job,
    output,
    *,
    binary,
    seed,
    msa_rows=1024,
    zero_deletions=True,
    retention="standard",
    timeout=600,
    environment=None,
    model="boltz2",
    fold_bundle=None,
    allow_single_chain=False,
    design_positions=None,
):
    """Prepare an unconstrained protein binder/target input in its model dialect.

    Templates, modified residues, and bonded designs need additional integration.
    This internal primitive refuses them rather than dropping their conditioning.
    """
    from proteinhunters.gradients import (
        BONDED_FEATURE,
        COMPOSED_FEATURE,
        EF2_FEATURE,
        GRADIENT_MODELS,
        SUMMED_FEATURE,
    )

    if model not in GRADIENT_MODELS:
        raise ValueError("Design feature model integration unavailable: " + str(model))
    ef2 = model in EF2_FEATURE
    if ef2 and (fold_bundle is None or not Path(fold_bundle).is_dir()):
        raise ValueError(
            "ESMFold2 preparation requires its native fold_bundle directory"
        )
    if type(seed) is not int or seed < 0 or type(msa_rows) is not int or msa_rows < 1:
        raise ValueError("Invalid design seed or alignment depth")
    if (
        not math.isfinite(timeout)
        or timeout <= 0
        or retention not in ("standard", "debug")
    ):
        raise ValueError("Invalid timeout or retention policy")
    from proteinhunters.native import job_bytes

    raw = job_bytes(job if isinstance(job, (str, Path)) else bytes(job))
    original = json.loads(raw)
    chains = original.get("sequences", [])

    if len(chains) < 2 and not allow_single_chain:
        raise ValueError("Unbonded protein binder and target chains required")
    if original.get("bondedAtomPairs") and model not in BONDED_FEATURE:
        raise ValueError(
            f"Bonded (cyclic) design is unverified for {model!r}: the same job with "
            "and without its bondedAtomPairs gives the same loss, so the bond would "
            "be dropped silently rather than conditioning the design"
        )
    if not chains:
        raise ValueError("A design job needs at least the binder chain")

    if original.get("constraints"):
        raise ValueError(
            "Pocket/contact constraints are not yet read by the gradient worker; "
            "the design would run unconditioned. Folding supports them, design "
            "does not"
        )
    ids, lengths, kinds = [], [], []
    for i, entry in enumerate(chains):
        if i == 0 and (
            len(entry) != 1 or not (set(entry) <= {"protein", "dna", "rna"})
        ):
            raise ValueError("The designed binder must be a protein, dna, or rna chain")
        if set(entry) - {"protein", "ligand", "dna", "rna"}:
            raise ValueError(
                "Protein binder with protein, ligand, DNA or RNA targets required"
            )
        nucleic = next((k for k in ("dna", "rna") if k in entry), None)
        if nucleic:
            if ef2:
                raise ValueError(
                    "ESMFold2 reads protein chains only; a DNA or RNA target would "
                    "be dropped from its features"
                )
            strand = entry[nucleic]
            cid = strand.get("id")
            sequence = strand.get("sequence", "")
            bases = DNA_BASES if nucleic == "dna" else RNA_BASES
            if (
                not isinstance(cid, str)
                or not cid
                or cid in ids
                or not sequence
                or set(sequence) - bases
            ):
                raise ValueError(
                    "Unique chain IDs and supported DNA or RNA sequences required"
                )
            if strand.get("modifications"):
                raise ValueError("Modified-residue design integration pending")
            kinds.append("nucleic")
            ids.append(cid)
            lengths.append(len(sequence))
            continue
        if "ligand" in entry:
            kinds.append("ligand")
            ligand = entry["ligand"]
            cid = ligand.get("id")
            if not isinstance(cid, str) or not cid or cid in ids:
                raise ValueError(
                    "Unique chain IDs and supported protein sequences required"
                )
            if not (ligand.get("ccdCodes") or ligand.get("smiles")):
                raise ValueError("A ligand target needs ccdCodes or smiles")
            ids.append(cid)
            lengths.append(0)
            continue
        protein = entry["protein"]
        cid, sequence = protein.get("id"), protein.get("sequence", "")
        if (
            not isinstance(cid, str)
            or not cid
            or cid in ids
            or not sequence
            or set(sequence) - set(AA20 + ("X" if i == 0 else ""))
        ):
            raise ValueError(
                "Unique chain IDs and supported protein sequences required"
            )
        if protein.get("modifications"):
            raise ValueError("Modified-residue design integration pending")
        if ef2 and protein.get("templates"):
            raise ValueError("Template design is unsupported for ESMFold2")

        if protein.get("templates") and model in SUMMED_FEATURE:
            raise ValueError(
                "Template design integration pending for the summed-target-feature "
                f"model {model!r}; its fused template block is not built by the "
                "gradient worker, so the template would be dropped silently"
            )

        if protein.get("templates") and model in COMPOSED_FEATURE:
            raise ValueError(
                f"Template design integration is unverified for {model!r}: its "
                "template dialect is its own and only its sequence gradient has "
                "been measured"
            )
        if i == 0 and any(protein.get(k) for k in ("unpairedMsa", "pairedMsa")):
            raise ValueError(
                "Binder MSA updates during optimization are not yet integrated"
            )
        kinds.append("protein")
        ids.append(cid)
        lengths.append(len(sequence))
    if ids[0] != "A":
        raise ValueError("Binder must be first, with chain ID A")
    prepared = copy.deepcopy(original)
    if "protein" in prepared["sequences"][0]:
        prepared["sequences"][0]["protein"]["sequence"] = chains[0]["protein"][
            "sequence"
        ].replace("X", "A")
    trimmed = []

    for entry in prepared["sequences"]:
        if "protein" not in entry:
            continue
        protein = entry["protein"]
        msa = protein.get("unpairedMsa")
        if isinstance(msa, str) and msa.startswith(">"):
            records = msa.split("\n>")
            if len(records) > msa_rows:
                kept = records[0] + "".join("\n>" + r for r in records[1:msa_rows])
                protein["unpairedMsa"] = kept if kept.endswith("\n") else kept + "\n"
                trimmed.append(
                    {
                        "chain": protein["id"],
                        "input_rows": len(records),
                        "kept_rows": msa_rows,
                    }
                )
    prepared["modelSeeds"] = [seed + 1]

    binary = Path(binary).absolute()
    if ef2:
        binary = binary.with_name("ef2-featurise")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError("Native featurizer executable required")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "input.json").write_bytes(raw)
    prepared_raw = (json.dumps(prepared, indent=2, allow_nan=False) + "\n").encode()
    (output / "placeholder.json").write_bytes(prepared_raw)

    family = design_family(model)
    command = [
        str(binary),
        str(output / "raw"),
        "--no-weights",
        "--family=" + family,
        "--max-msa=" + str(msa_rows),
        "--seed=" + str(seed + 1),
        "--job=" + str(output / "placeholder.json"),
    ]
    if ef2:
        from proteinhunters.native import ef2_alignments

        alignments = ef2_alignments(prepared)
        native_job = copy.deepcopy(prepared)
        for entry in native_job["sequences"]:
            if "protein" not in entry:
                continue
            entry["protein"].pop("unpairedMsa", None)
            entry["protein"].pop("pairedMsa", None)
        native_path = output / "native-job.json"
        native_path.write_text(json.dumps(native_job, allow_nan=False) + "\n")
        command = [
            str(binary),
            str(output / "raw"),
            "--fold-bundle=" + str(Path(fold_bundle).resolve()),
            "--max-msa=" + str(msa_rows),
            "--seed=" + str(seed + 1),
            "--job=" + str(native_path),
        ]
        alignment_paths = []
        for index, alignment in enumerate(alignments):
            alignment_path = output / f"chain-{index}.a3m"
            alignment_path.write_text(alignment)
            alignment_paths.append(str(alignment_path))
        if alignment_paths:
            command.append("--a3m=" + ",".join(alignment_paths))
    record = {
        "status": "running",
        "argv": command,
        "binary_sha256": sha256(binary),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "placeholder_sha256": hashlib.sha256(prepared_raw).hexdigest(),
        "seed": seed,
        "feature_seed": seed + 1,
        "retention": retention,
        "model": model,
        "native_family": family,
        "conformer_policy": "native " + model + " stored conformers",
        "msa_prefix_trimming": trimmed,
        "reference_feature_parity_qualified": False,
    }
    started = time.perf_counter()
    try:
        with (output / "featurization.log").open("x") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=environment,
                check=True,
            )
        archive = FeatureArchive(output / "raw")
        n = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
        asym = archive.tensor("asym_id" if ef2 else "batch.features.asymId", "i", n)

        if ef2 and "lm/token_to_row" in archive.entries:
            flags = archive.tensor("lm/token_to_row", "i", n) < 0
        elif "batch.isLigand" in archive.entries:
            flags = archive.tensor("batch.isLigand", "i", n).astype(bool)
        else:
            flags = np.zeros(n, bool)
        base = 0 if ef2 else 1
        polymer_ids = [base + i for i, k in enumerate(kinds) if k != "ligand"]
        polymer_lengths = [
            length for length, kind in zip(lengths, kinds) if kind != "ligand"
        ]
        if int((~flags).sum()) != sum(polymer_lengths):
            raise ValueError("Native featurization changed polymer token count")
        if not np.array_equal(asym[~flags], np.repeat(polymer_ids, polymer_lengths)):
            raise ValueError("Native token chain ordering does not match input")
        ligand_ids = {base + i for i, k in enumerate(kinds) if k == "ligand"}
        if set(asym[flags].tolist()) - ligand_ids:
            raise ValueError("Native featurization flagged a protein chain as ligand")
        if ligand_ids and not flags.any():
            raise ValueError("Ligand target produced no ligand tokens")
        design_mask = asym == base
        if design_positions is not None:
            binder_tokens = np.flatnonzero(design_mask)
            keep = np.zeros(len(binder_tokens), dtype=bool)
            for pos in design_positions:
                if pos < 0 or pos >= len(binder_tokens):
                    raise ValueError(f"design_position {pos} out of binder range")
                keep[pos] = True
            if not keep.any():
                raise ValueError("design_positions must select at least one token")
            design_mask = np.zeros(n, dtype=bool)
            design_mask[binder_tokens[keep]] = True
        if ef2:
            archive.entries["design_mask"] = ("i", design_mask.astype("<i4"))
            archive.entries["target_mask"] = ("i", (asym != 0).astype("<i4"))
            if zero_deletions and "msa/deletion" in archive.entries:
                kind, values = archive.entries["msa/deletion"]
                archive.entries["msa/deletion"] = (kind, np.zeros_like(values))
            archive.write(output / "features")
            record["preparation"] = {
                "dialect": "ef2",
                "msa_rows": archive.metadata("meta/msa_depth"),
                "zero_deletions": zero_deletions,
            }
        elif not any(e["protein"].get("pairedMsa") for e in chains if "protein" in e):
            record["duplicate_query_rows_removed"] = remove_duplicate_query_rows(
                archive
            )
        else:
            record["duplicate_query_rows_removed"] = 0
        if not ef2:
            record["preparation"] = prepare_design_features(
                archive,
                output / "features",
                design_mask=design_mask,
                target_mask=asym != 1,
                msa_rows=msa_rows,
                zero_deletions=zero_deletions,
            )
        record["status"] = "completed"
        if retention == "standard":
            shutil.rmtree(output / "raw")
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        (output / "featurization.json").write_text(json.dumps(record, indent=2) + "\n")
    return output / "features", record
