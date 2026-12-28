"""Download exact structure-model weights and verify their published SHA-256.

Run this with the project environment active, for example
`.venv/bin/python tools/fetch_weights.py --model boltz2 --weights-root ./weights`,
so that the `proteinhunters` package is importable.
"""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from proteinhunters.model_catalog import (
    BASE,
    COMPANIONS,
    DEPENDENCIES,
    DEPENDENCY_LICENCES,
    LICENCES,
    MODELS,
)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch(root, native, remote, revision, *, marker=True):
    directory = Path(root) / ("af3am-" + native)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(remote).name
    url = BASE + revision + "/" + remote
    api = (
        "https://huggingface.co/api/models/sokrypton/af3-any-model/tree/"
        + revision
        + "/"
        + str(Path(remote).parent)
    )
    with urllib.request.urlopen(api, timeout=60) as response:
        files = json.load(response)
    item = next((entry for entry in files if entry["path"] == remote), None)
    if item is None:
        raise ValueError(
            "No file named "
            + remote
            + " at revision "
            + revision
            + "; the published layout may have changed"
        )
    expected = item.get("lfs", {}).get("oid")
    if not expected:
        raise ValueError("No published SHA-256 for " + remote)
    if path.exists():
        if path.stat().st_size != item["size"] or digest(path) != expected:
            raise ValueError(
                "Existing weights differ; refusing to replace " + str(path)
            )
    else:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial") as partial:
            with urllib.request.urlopen(url, timeout=120) as response:
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    partial.write(chunk)
            partial.flush()
            candidate = Path(partial.name)
            if (
                candidate.stat().st_size != item["size"]
                or digest(candidate) != expected
            ):
                raise ValueError("Downloaded weights failed size/SHA-256 verification")
            # Preserve an existing file if another download finished first.
            try:
                os.link(candidate, path)
            except FileExistsError as error:
                if digest(path) != expected:
                    raise ValueError(
                        "Conflicting weights appeared during download"
                    ) from error
    if marker:
        (directory / ".source").write_text(url)
    print(f"Verified {path.name}: {expected}")
    return path


def resolve_models(spec):
    if spec == "all":
        return sorted(MODELS)
    names = [item.strip() for item in spec.split(",") if item.strip()]
    unknown = [name for name in names if name not in MODELS]
    if not names or unknown:
        raise ValueError(
            f"Unknown model(s): {', '.join(unknown)}. Choose 'all' or any of: {', '.join(sorted(MODELS))}"
        )
    return names


def print_licence_notice(model):
    licence, url = LICENCES.get(model, (None, None))
    if licence and url:
        print(f"Model {model}: {licence} — review publisher terms at {url}")
    for dep_name, _, _ in DEPENDENCIES.get(model, []):
        dep_licence, dep_url = DEPENDENCY_LICENCES.get(dep_name, (None, None))
        if dep_licence and dep_url:
            print(
                f"  Dependency {dep_name}: {dep_licence} — review publisher terms at {dep_url}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="boltz2",
        help="model name, comma-separated list, or 'all' (all 11 open models)",
    )
    parser.add_argument("--weights-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        selected = resolve_models(args.model)
    except ValueError as error:
        parser.error(str(error))
    for model in selected:
        print_licence_notice(model)
        native, remote, revision = MODELS[model]
        for dependency in DEPENDENCIES.get(model, []):
            fetch(args.weights_root, *dependency)
        if model in COMPANIONS:
            fetch(
                args.weights_root,
                native,
                str(Path(remote).with_name(COMPANIONS[model])),
                revision,
                marker=False,
            )
        fetch(args.weights_root, native, remote, revision)


if __name__ == "__main__":
    main()
