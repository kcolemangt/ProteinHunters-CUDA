"""Seeded generation inputs; no model runtime or process-global RNG mutation."""

import math
import random

import numpy as np

AA20 = "ARNDCQEGHILKMFPSTWYV"
DEFAULT_HALLUCINATION_INITIALIZATION = "gaussian_logits"
DESIGN_INITIALIZATION_MODES = (
    "gaussian_logits",
    "gumbel_softmax",
    "gaussian_softmax",
    "uniform",
    "random_onehot",
)


def percent_x(
    *,
    minimum,
    maximum,
    percent=70,
    percent_range=None,
    seed,
    design_index=0,
    attempt=0,
    alphabet="protein",
    exclude_proline=True,
    sequence=None,
):
    "Process and validate the requested data."
    if alphabet not in ("protein", "antibody", "dna", "rna"):
        raise ValueError("Unknown binder alphabet")
    if any(type(v) is not int or v < 0 for v in (seed, design_index, attempt)):
        raise ValueError(
            "Seeds and design/attempt indices must be nonnegative integers"
        )
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or not 1 <= minimum <= maximum
    ):
        raise ValueError("Invalid binder length range")
    if not math.isfinite(percent) or not 0 <= percent <= 100:
        raise ValueError("Percent-X must be between 0 and 100")
    if percent_range is not None:
        low, high = percent_range
        if type(low) is not int or type(high) is not int or not 0 <= low <= high <= 100:
            raise ValueError("Invalid Percent-X range")
    rng = random.Random(seed + design_index * 1000 + attempt)
    length = rng.randint(minimum, maximum)
    fraction = percent if percent_range is None else rng.randint(*percent_range)
    protein = alphabet in ("protein", "antibody")
    letters = (
        ("ACDEFGHIKLMNQRSTVWY" + ("" if exclude_proline else "P"))
        if protein
        else ("ACGT" if alphabet == "dna" else "AUCG")
    )
    masked = round(length * (fraction / 100))
    if sequence is not None:
        pad = "X" if protein else "N"
        given = list(sequence)
        if not given:
            raise ValueError("A supplied binder sequence must not be empty")

        allowed = set(AA20 if protein else letters) | {pad}
        if not set(given) <= allowed:
            bad = "".join(sorted(set(given) - allowed))
            raise ValueError(
                f"A supplied binder sequence has residues outside the "
                f"{alphabet} alphabet: {bad}"
            )

        hidden = round(len(given) * (fraction / 100))
        for i in rng.sample(range(len(given)), hidden):
            given[i] = pad
        return "".join(given)
    drawn = ["X" if protein else "N"] * masked + rng.choices(letters, k=length - masked)
    rng.shuffle(drawn)
    return "".join(drawn)


def cdr_positions(specification, length):
    """Interpret explicit 1-based inclusive CDR ranges without renumbering."""
    positions = set()
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        start, _, end = item.partition("-")
        low, high = int(start), int(end or start)
        if not 1 <= low <= high <= length:
            raise ValueError(f"CDR range outside sequence: {item}")
        positions.update(range(low - 1, high))
    if not positions:
        raise ValueError("No CDR positions supplied")
    return positions


def antibody_mask(sequence, specification, percent=100):
    if not sequence or any(aa not in AA20 for aa in sequence):
        raise ValueError("Framework must contain standard amino acids")
    if not math.isfinite(percent) or not 0 <= percent <= 100:
        raise ValueError("CDR Percent-X must be between 0 and 100")
    positions = cdr_positions(specification, len(sequence))
    masked = [aa if i not in positions else "X" for i, aa in enumerate(sequence)]
    if percent < 100:
        keep = round(len(positions) * (100 - percent) / 100)
        for i in random.Random(111).sample(list(positions), keep):
            masked[i] = sequence[i]
    fixed = {i: aa for i, aa in enumerate(masked) if aa != "X"}
    return "".join(masked), fixed


def gumbel_soft(mask, *, scale=2.0, seed=0, omit="C", alphabet="protein"):
    "Process and validate the requested data."
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1 or not mask.size:
        raise ValueError("A nonempty token mask is required")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive and finite")
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if alphabet not in ("protein", "dna", "rna"):
        raise ValueError("Unknown Gumbel alphabet")
    rng = np.random.default_rng(seed)
    if alphabet == "protein":
        excluded = set(omit.replace(",", "").upper())
        if excluded - set(AA20) or excluded == set(AA20):
            raise ValueError("Invalid omitted amino acids")
        values = rng.gumbel(size=(len(mask), 20)).astype(np.float32)
        for aa in excluded:
            values[:, AA20.index(aa)] = -1e9
        values *= float(scale)
    else:
        values = rng.gumbel(size=(len(mask), 4)).astype(np.float32) * float(scale)
    values -= values.max(axis=-1, keepdims=True)
    probabilities = np.exp(values)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    if alphabet == "protein":
        probabilities[~mask] = 1 / 20
        return probabilities.astype(np.float32)
    columns = [26, 27, 28, 29] if alphabet == "dna" else [22, 23, 24, 25]
    result = np.zeros((len(mask), 30), np.float32)
    result[:, columns] = probabilities
    result[~mask] = 0
    result[~mask, columns[0]] = 1
    return result


def dna_reverse_complement(soft):
    soft = np.asarray(soft)
    if soft.ndim != 2 or soft.shape[1] != 30:
        raise ValueError("Expected 30-channel DNA soft sequence")
    result = np.zeros_like(soft)
    result[:, [29, 28, 27, 26]] = soft[:, [26, 27, 28, 29]]
    return result[::-1].copy()


def default_initialization_scale(mode):
    return 0.01 if mode == "gaussian_logits" else 2.0


def design_distribution(mask, *, scale=None, omit="C", seed=0, mode="gumbel_softmax"):
    "Process and validate the requested data."
    mask = np.asarray(mask, dtype=bool)
    if scale is None:
        scale = default_initialization_scale(mode)
    if mask.ndim != 1 or not mask.size or not mask.any():
        raise ValueError("Nonempty design mask required")
    if mode not in DESIGN_INITIALIZATION_MODES or not math.isfinite(scale) or scale < 0:
        raise ValueError("Invalid design initialization mode or scale")
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative integer seed required")
    excluded = set((omit or "").replace(",", "").upper())
    if excluded - set(AA20) or excluded == set(AA20):
        raise ValueError("Invalid omitted amino acids")
    if mode == "gumbel_softmax" and scale > 0:
        return gumbel_soft(mask, scale=scale, omit="".join(excluded), seed=seed)
    allowed = np.array([aa not in excluded for aa in AA20])
    rng = np.random.default_rng(seed)
    p = np.zeros((len(mask), 20), dtype=np.float32)
    if mode == "gaussian_logits":
        p = rng.standard_normal(p.shape, dtype=np.float32) * np.float32(scale)
        p[:, ~allowed] = 0
    elif mode == "random_onehot":
        p[np.arange(len(mask)), rng.choice(np.flatnonzero(allowed), len(mask))] = 1.0
    else:
        x = (
            rng.normal(size=p.shape).astype(np.float32) * scale
            if mode == "gaussian_softmax"
            else np.zeros_like(p)
        )
        x[:, ~allowed] = -np.inf
        x -= x.max(axis=-1, keepdims=True)
        p = np.exp(x)
        p /= p.sum(axis=-1, keepdims=True)
    p[~mask] = 1.0 / 20.0
    return p
