"""Prepare native design masks and alignment depth without model-framework imports."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np


class FeatureArchive:
    """Read and rebuild the native float32/int32 archive with validated offsets."""

    def __init__(self, directory):
        directory = Path(directory)
        index = (directory / "model.idx").read_bytes()
        binary = (directory / "model.bin").read_bytes()
        if not binary or len(binary) % 4:
            raise ValueError("Invalid native feature binary size")
        self.source_hashes = {
            "model.idx": hashlib.sha256(index).hexdigest(),
            "model.bin": hashlib.sha256(binary).hexdigest(),
        }
        self.entries = {}
        for line in index.decode().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 3 or parts[1] in self.entries:
                raise ValueError("Malformed or duplicate native feature entry")
            kind, name = parts[:2]
            if kind == "m" and len(parts) == 3:
                value = float(parts[2])
                if not math.isfinite(value):
                    raise ValueError("Nonfinite native metadata")
            elif kind in ("i", "t") and len(parts) == 4:
                offset, length = map(int, parts[2:])
                if min(offset, length) < 0 or offset + length > len(binary) // 4:
                    raise ValueError("Native feature tensor exceeds binary bounds")
                value = np.frombuffer(
                    binary,
                    dtype="<i4" if kind == "i" else "<f4",
                    count=length,
                    offset=offset * 4,
                ).copy()
            else:
                raise ValueError("Unsupported native feature entry")
            self.entries[name] = (kind, value)

    def metadata(self, name):
        kind, value = self.entries[name]
        if kind != "m" or value < 1 or value != int(value):
            raise ValueError("Positive integral metadata required: " + name)
        return int(value)

    def tensor(self, name, kind, length):
        actual, value = self.entries[name]
        if actual != kind or len(value) != length:
            raise ValueError("Unexpected native tensor kind/length: " + name)
        return value

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        lines, chunks, offset = [], [], 0
        for name, (kind, value) in self.entries.items():
            if kind == "m":
                lines.append(f"m {name} {value:.17g}")
            else:
                data = np.asarray(
                    value, dtype="<i4" if kind == "i" else "<f4"
                ).tobytes()
                lines.append(f"{kind} {name} {offset} {len(data) // 4}")
                chunks.append(data)
                offset += len(data) // 4
        index = ("\n".join(lines) + "\n").encode()
        binary = b"".join(chunks)
        (directory / "model.idx").write_bytes(index)
        (directory / "model.bin").write_bytes(binary)
        return {
            "model.idx": hashlib.sha256(index).hexdigest(),
            "model.bin": hashlib.sha256(binary).hexdigest(),
        }


class EsmcSequenceFeatures:
    """Provide the current binder tokens without rebuilding the fold features."""

    # ESM-C vocabulary used by the native EF2 featurizer.
    TOKEN_IDS = {
        amino_acid: token_id
        for token_id, amino_acid in enumerate("LAGVSERTIDPKQNFYMHWC", start=4)
    }

    def __init__(self, features, directory):
        features = Path(features)
        archive = FeatureArchive(features)
        n = archive.metadata("meta/tokens")
        mask = archive.tensor("design_mask", "i", n).astype(bool)
        self.rows = archive.tensor("lm/token_to_row", "i", n)[mask]
        self.ids = archive.tensor("lm/ids", "i", archive.metadata("meta/lm_rows"))
        if (
            not self.rows.size
            or self.rows.min() < 0
            or self.rows.max() >= len(self.ids)
            or np.unique(self.rows).size != self.rows.size
        ):
            raise ValueError(
                "ESMC refresh needs one language-model row per binder residue"
            )
        # Use a different backing file from the batch currently mapped by the worker.
        entry = next(
            line.split()
            for line in (features / "model.idx").read_text().splitlines()
            if line.split()[0:2] == ["i", "lm/ids"]
        )
        self.offset = int(entry[2]) * self.ids.itemsize
        self.paths = (Path(directory) / "even", Path(directory) / "odd")
        for path in self.paths:
            path.mkdir(parents=True)
            for name in ("model.idx", "model.bin"):
                shutil.copyfile(features / name, path / name)

    def update(self, step, sequence):
        if len(sequence) != self.rows.size:
            raise ValueError("Current binder sequence must match the ESMC design rows")
        self.ids[self.rows] = [self.TOKEN_IDS[aa] for aa in sequence]
        path = self.paths[step % len(self.paths)]
        with (path / "model.bin").open("r+b") as stream:
            stream.seek(self.offset)
            stream.write(self.ids.tobytes())
        return path


def prepare_design_features(
    source, output, *, design_mask, target_mask, msa_rows, zero_deletions=False
):
    """Preserve a requested fixed-prefix MSA depth, including masked padding.

    This is a preparation primitive, not the complete original featurization
    recipe. Source archives are immutable. No alignment rows are dropped silently.
    """
    if type(msa_rows) is not int or msa_rows < 1:
        raise ValueError("Positive integral MSA row count required")
    archive = source if isinstance(source, FeatureArchive) else FeatureArchive(source)
    tokens = archive.metadata("batch.tokens")
    pool = archive.metadata("batch.sequences")
    masks = []
    for name, mask in (("design", design_mask), ("target", target_mask)):
        mask = np.asarray(mask)
        if mask.shape != (tokens,) or not np.isin(mask, [0, 1]).all():
            raise ValueError("Binary design/target masks must match tokens")

        if name == "design" and not mask.any():
            raise ValueError("Nonempty binary design/target masks must match tokens")
        masks.append(mask.astype("<i4"))
    if np.any(masks[0] & masks[1]):
        raise ValueError("Design and target masks overlap")
    if pool > msa_rows:
        raise ValueError(
            "Prepared MSA pool exceeds requested depth; select rows explicitly first"
        )
    packed = archive.tensor("batch.msaPacked", "i", pool * tokens).reshape(pool, tokens)
    rows = np.zeros((msa_rows, tokens), dtype="<i4")
    rows[:pool] = packed
    if zero_deletions:
        rows &= ~0xFF00
        mean = archive.tensor("batch.deletionMean", "t", tokens)
        archive.entries["batch.deletionMean"] = ("t", np.zeros_like(mean))
    archive.entries["batch.msaPacked"] = ("i", rows.ravel())
    archive.entries["batch.sequences"] = ("m", msa_rows)
    archive.entries["batch.numMsa"] = ("m", msa_rows)
    for name, mask in zip(("batch.designMask", "batch.targetMask"), masks):
        archive.entries[name] = ("i", mask)
    output_hashes = archive.write(output)
    record = {
        "source_hashes": archive.source_hashes,
        "prepared_hashes": output_hashes,
        "tokens": tokens,
        "real_msa_rows": pool,
        "prepared_msa_rows": msa_rows,
        "masked_padding_rows": msa_rows - pool,
        "zero_deletions": bool(zero_deletions),
        "design_tokens": int(masks[0].sum()),
        "target_tokens": int(masks[1].sum()),
    }
    (Path(output) / "preparation.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def remove_duplicate_query_rows(archive):
    "Remove unpaired copies of row zero, preserving all other row order.\n\nNative featurization prepends a joint query row carrying every chain's query, and\n    the unpaired block then OPENS with the aligned chain's own query record. That\n    record adds nothing: row zero already holds it, at the same columns, with the same\n    deletion counts. Explicit paired blocks must be handled separately.\n\nSo a row is a query copy when, CHAIN BY CHAIN, it either matches row zero exactly or\n    is one non-query code repeated across that whole chain, and at least one chain\n    matches exactly. A real homolog differs from the query inside its own chain and is\n    not constant there, so it can never be removed by this; and a dialect whose padding\n    code happened to be a residue the query uses would simply keep the row."
    n = archive.metadata("batch.tokens")
    pool = archive.metadata("batch.sequences")
    paired_kind, paired = archive.entries.get("batch.pairedRows", ("m", 0))
    if paired_kind != "m" or paired not in (0, 1):
        raise ValueError("Explicit paired alignments need separate normalization")
    rows = archive.tensor("batch.msaPacked", "i", pool * n).reshape(pool, n)
    asym = archive.tensor("batch.features.asymId", "i", n)
    codes = rows & 0xFF
    query = np.unique(codes[0])
    exact, padded = [], []
    for chain in np.unique(asym):
        block = asym == chain
        exact.append((rows[:, block] == rows[0, block]).all(axis=1))
        residues = codes[:, block]
        padded.append(
            (residues == residues[:, :1]).all(axis=1) & ~np.isin(residues[:, 0], query)
        )
    exact, padded = np.array(exact), np.array(padded)
    keep = ~((exact | padded).all(axis=0) & exact.any(axis=0))
    keep[0] = True
    removed = int((~keep).sum())
    if removed:
        archive.entries["batch.msaPacked"] = ("i", rows[keep].ravel())
        archive.entries["batch.sequences"] = ("m", int(keep.sum()))
    return removed
