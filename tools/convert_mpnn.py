"""Prepare verified native MPNN checkpoints using the separate Torch interpreter.

Run after setup_mpnn.sh, or pass --output-dir to prepare an external weight store.
Source checkpoints and existing outputs are never replaced. All three public
checkpoints and the periodic table must match the recorded SHA-256 values.
"""

import argparse
import ast
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare_native import ROOT, prepare


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def periodic_table(source):
    """Read the literal table from the exact pinned source without importing it."""
    tree = ast.parse(Path(source).read_text())
    tables = [
        node.value.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and target.attr == "periodic_table_features"
            for target in node.targets
        )
        and isinstance(node.value, ast.Call)
        and node.value.args
    ]
    if len(tables) != 1:
        raise ValueError("Expected one periodic table in pinned LigandMPNN source")
    try:
        values = ast.literal_eval(tables[0])
    except (ValueError, TypeError) as error:
        raise ValueError("Periodic table must be a literal integer matrix") from error
    if len(values) != 3 or any(len(row) != 119 for row in values):
        raise ValueError("Expected a 3 by 119 periodic table")
    return struct.pack("<357i", *(value for row in values for value in row))


def publish(candidate, target, expected):
    """Verify before atomic publication; preserve conflicting existing files."""
    if digest(candidate) != expected:
        raise ValueError("Converted checkpoint SHA-256 mismatch: " + target.name)
    try:
        os.link(candidate, target)
    except FileExistsError as error:
        if digest(target) != expected:
            raise ValueError(
                "Existing native checkpoint differs: " + str(target)
            ) from error


def convert(root=ROOT, output=None):
    root = Path(root)
    mpnn = prepare(root / "tools/mpnn-source.json")
    native = prepare(root / "upstream.json")
    manifest = json.loads((root / "tools/mpnn-source.json").read_text())
    output = Path(output or native / "mpnn/weights")
    # Verify every input first, including on a repeat invocation.
    for name, expected in manifest["checkpoints"].items():
        if digest(mpnn / "model_params" / name) != expected:
            raise ValueError("MPNN checkpoint SHA-256 mismatch: " + name)
    output.mkdir(parents=True, exist_ok=True)
    for name in manifest["checkpoints"]:
        target = output / (Path(name).stem + ".bin")
        expected = manifest["native_checkpoints"][target.name]
        if target.exists():
            if digest(target) != expected:
                raise ValueError("Existing native checkpoint differs: " + str(target))
            continue
        with tempfile.TemporaryDirectory(prefix=".mpnn-convert-", dir=output) as tmp:
            candidate = Path(tmp) / target.name
            subprocess.run(
                [
                    sys.executable,
                    str(native / "mpnn/convert_weights.py"),
                    str(mpnn / "model_params" / name),
                    str(candidate),
                ],
                check=True,
            )
            publish(candidate, target, expected)
    with tempfile.TemporaryDirectory(prefix=".mpnn-table-", dir=output) as tmp:
        candidate = Path(tmp) / "periodic_table.bin"
        candidate.write_bytes(periodic_table(mpnn / "model_utils.py"))
        publish(
            candidate,
            output / candidate.name,
            manifest["native_checkpoints"][candidate.name],
        )
    print("Native MPNN checkpoint inventory verified: " + str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    convert(output=args.output_dir)


if __name__ == "__main__":
    main()
