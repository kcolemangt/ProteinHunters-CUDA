"""Explicit, validated per-prediction soft protein input for the native backend."""

import math


def serialize(probabilities, mask, length):
    rows = list(probabilities)
    mask = list(mask)
    if len(rows) != length or len(mask) != length or length < 1:
        raise ValueError("Soft input must match the binder length")
    lines = [f"PH_SOFT_V1 {length}"]
    for active, row in zip(mask, rows):
        if active not in (0, 1):
            raise ValueError("Soft mask must be binary")
        values = [float(v) for v in row]
        if (
            len(values) != 20
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or abs(sum(values) - 1) > 2e-6
        ):
            raise ValueError(
                "Expected 20 normalized amino-acid probabilities per residue"
            )
        lines.append(
            str(int(active)) + " " + " ".join(format(v, ".9g") for v in values)
        )
    return "\n".join(lines) + "\n"
