"""Fetch and verify the complete native fork pinned by upstream.json."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(source, *args):
    return subprocess.check_output(
        ["git", "-C", str(source), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def prepare(manifest_path=ROOT / "upstream.json", *, source=None, fetch=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    pin, tree = manifest["commit"], manifest["tree"]
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (pin, tree)):
        raise ValueError("Native commit and tree must be full Git object IDs")
    source = Path(
        source or manifest_path.parent / manifest["source_directory"]
    ).resolve()
    if not source.exists():
        if not fetch:
            raise RuntimeError(
                "Native source is missing. Run python tools/prepare_native.py --fetch"
            )
        source.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".native-fetch-", dir=source.parent
        ) as temp:
            checkout = Path(temp) / "checkout"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    manifest["repository"],
                    str(checkout),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", pin], check=True
            )
            verify(checkout, pin, tree)
            checkout.rename(source)
    verify(source, pin, tree)
    return source


def verify(source, pin, tree):
    if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source:
        raise RuntimeError("Native source must be its own Git checkout")
    if git(source, "rev-parse", "HEAD") != pin:
        raise RuntimeError(
            "Native source pin mismatch; preserve local changes and fetch "
            "the pinned source into a new directory"
        )
    if git(source, "rev-parse", "HEAD^{tree}") != tree:
        raise RuntimeError("Native source tree does not match upstream.json")
    changes = git(source, "status", "--porcelain", "--untracked-files=all")
    if changes:
        raise RuntimeError(
            "Native source has uncommitted or untracked changes:\n" + changes
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing source; never overwrite an existing checkout",
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "upstream.json")
    parser.add_argument(
        "--source", type=Path, help="Override the native checkout directory"
    )
    args = parser.parse_args(argv)
    try:
        source = prepare(args.manifest, source=args.source, fetch=args.fetch)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Native setup failed: {error}\n")
    print(f"Native fork commit and complete source tree verified: {source}")


if __name__ == "__main__":
    main()
