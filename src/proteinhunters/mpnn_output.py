"""Scoped suppression of disposable upstream MPNN backbone PDB writes."""

import importlib
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def backbone_output_policy(command, *, skip=False):
    """Intercept only run.py's ProDy writer in its exact output/backbones folder.

    The external source is unchanged. Packed structures and every other write
    still use the original writer. The import proxy exists for one serial worker
    request and is always restored, including on upstream exceptions.
    """
    stats = {"suppressed_backbone_writes": 0}
    if not skip:
        yield stats
        return
    if command.count("--out_folder") != 1:
        raise ValueError("Backbone output policy requires one explicit --out_folder")
    index = command.index("--out_folder") + 1
    if index >= len(command):
        raise ValueError("Missing MPNN output folder")
    directory = (Path(command[index]) / "backbones").resolve()
    original = importlib.import_module("prody")
    writer = original.writePDB

    def write_pdb(filename, *args, **kwargs):
        if isinstance(filename, (str, os.PathLike)):
            path = Path(filename)
            if path.suffix == ".pdb" and path.resolve().parent == directory:
                stats["suppressed_backbone_writes"] += 1
                return str(filename)
        return writer(filename, *args, **kwargs)

    proxy = types.ModuleType("prody")
    proxy.__dict__.update(original.__dict__)
    proxy.writePDB = write_pdb
    sys.modules["prody"] = proxy
    try:
        yield stats
    finally:
        sys.modules["prody"] = original
