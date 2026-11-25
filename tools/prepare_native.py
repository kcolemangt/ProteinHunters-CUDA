"""Fetch and verify the complete native fork pinned by upstream.json."""

import argparse
import contextlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Git asks for a username on the terminal when an HTTPS remote refuses an
# anonymous fetch, which turns "you do not have access" into a script that
# hangs waiting for input nobody knows to give. Refusing the prompt turns it
# back into an error we can explain.
NO_PROMPT = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_SSH_COMMAND": "ssh -o BatchMode=yes",
}

ACCESS_HINTS = (
    "could not read username",
    "authentication failed",
    "permission denied",
    "repository not found",
    "terminal prompts disabled",
    "please make sure you have the correct access rights",
)


def git(source, *args):
    return subprocess.check_output(
        ["git", "-C", str(source), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def _clone_failure(repository, stderr):
    """Say which of the two causes it was, because they need opposite fixes.

    This deliberately does not state whether that repository is public: that
    changes without this file changing, and a stale reassurance is worse than
    none. README.md carries the current status, in one place.
    """
    detail = (stderr or "").strip()
    denied = any(hint in detail.lower() for hint in ACCESS_HINTS)
    if denied:
        return (
            f"No access to the pinned native source at {repository}.\n"
            "It is a separate repository from this one, and your Git has no "
            "credentials it will accept. The Python package, its tests and "
            "both CLIs do not need it; only the CUDA build and GPU runs do.\n"
            "If you have access, authenticate first (`gh auth login`, or an "
            "SSH key) and run this command again. See README.md for what "
            "works without it.\n"
            f"Git reported: {detail}"
        )
    return f"Could not clone the pinned native source from {repository}.\n{detail}"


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
        # Track the directories this call creates, so a failed fetch leaves the
        # tree as it found it. An empty native/ is not harmless here: the
        # package treats native/ as one of the two markers of a complete
        # checkout, so leaving one behind makes layout.root() resolve
        # conventional paths to a binary that was never fetched, and the next
        # command fails deep inside a run instead of saying what is missing.
        made = []
        for parent in (source.parent, *source.parent.parents):
            if parent.exists():
                break
            made.append(parent)
        source.parent.mkdir(parents=True, exist_ok=True)
        try:
            return _fetch(manifest, source, pin, tree)
        except BaseException:
            for parent in made:
                with contextlib.suppress(OSError):
                    parent.rmdir()  # only ever removes it while it is empty
            raise
    verify(source, pin, tree)
    return source


def _fetch(manifest, source, pin, tree):
    """Clone into a temporary directory and move it into place once verified."""
    with tempfile.TemporaryDirectory(
        prefix=".native-fetch-", dir=source.parent
    ) as temp:
        checkout = Path(temp) / "checkout"
        clone = subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                manifest["repository"],
                str(checkout),
            ],
            check=False,
            env={**os.environ, **NO_PROMPT},
            text=True,
            stderr=subprocess.PIPE,
        )
        if clone.returncode:
            raise RuntimeError(_clone_failure(manifest["repository"], clone.stderr))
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
