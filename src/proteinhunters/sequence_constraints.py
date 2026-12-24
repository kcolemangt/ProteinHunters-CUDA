"""Explicit fixed binder identities, independent of model runtimes."""

import numpy as np

from proteinhunters.initialization import AA20


def fixed_token_arrays(binder_mask, positions):
    binder_mask = np.asarray(binder_mask, dtype=bool)
    if binder_mask.ndim != 1:
        raise ValueError("One-dimensional binder mask required")
    tokens = np.flatnonzero(binder_mask)
    fixed = np.zeros(len(binder_mask), dtype=bool)
    values = np.zeros((len(binder_mask), 20), dtype=np.float32)
    for position, identity in (positions or {}).items():
        if type(position) is not int or not 0 <= position < len(tokens):
            raise ValueError("Fixed position outside binder")
        if not isinstance(identity, str) or len(identity) != 1 or identity not in AA20:
            raise ValueError("Fixed identity must be a canonical amino acid")
        fixed[tokens[position]] = True
        values[tokens[position], AA20.index(identity)] = 1.0
    return fixed, values


def restore_fixed(sequence, positions):
    fixed_token_arrays(np.ones(len(sequence), dtype=bool), positions)
    letters = list(sequence)
    for position, identity in (positions or {}).items():
        letters[position] = identity
    return "".join(letters)
