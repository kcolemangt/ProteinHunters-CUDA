"""Bundle the pinned native source without weights, binaries or Git history.

Maintainer tool: run after updating upstream.json and checking out its exact pin.
The archive is a deterministic Git export. Its commit object lets setup restore
the original source identity, so offline builds use the same verification as
fetched checkouts. Nothing is downloaded or published by this command.
"""

import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from prepare_native import ROOT, verify


def bundle(root=ROOT):
    root = Path(root)
    manifest_path = root / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    source = root / manifest["source_directory"]
    verify(source, manifest["commit"], manifest["tree"])
    archive = subprocess.check_output(
        ["git", "-C", str(source), "archive", "--format=tar", manifest["commit"]]
    )
    commit = subprocess.check_output(
        ["git", "-C", str(source), "cat-file", "commit", manifest["commit"]]
    )
    directory = root / "vendor"
    directory.mkdir(exist_ok=True)
    # filename and timestamp are excluded from the gzip header for reproducibility.
    path = directory / "colabfold-cuda.tar.gz"
    with path.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as out:
            out.write(archive)
    (directory / "colabfold-cuda.commit").write_bytes(commit)
    manifest["bundled_source"] = {
        "archive": "vendor/colabfold-cuda.tar.gz",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "commit_object": "vendor/colabfold-cuda.commit",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Bundled exact native source: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    bundle()
