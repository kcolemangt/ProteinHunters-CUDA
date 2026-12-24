"""Check declared CUDA and CPP pins against upstream main without changing them."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_REF = "refs/heads/main"
REMOTE_TIMEOUT_SECONDS = 30


def read_targets(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    upstream = manifest.get("upstream", manifest)
    targets = [("cuda", upstream), ("cpp", upstream["dependencies"]["cpp"])]
    result = []
    for name, entry in targets:
        repository, commit = entry["repository"], entry["commit"]
        if not isinstance(repository, str) or not repository.strip():
            raise ValueError(f"{name}: repository must be a nonempty string")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError(f"{name}: commit must be a full Git object ID")
        result.append((name, repository, commit))
    return result


def remote_head(repository):
    environment = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_SSH_COMMAND": "ssh -o BatchMode=yes",
    }
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--", repository, MAIN_REF],
            capture_output=True,
            text=True,
            timeout=REMOTE_TIMEOUT_SECONDS,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"git ls-remote timed out after {REMOTE_TIMEOUT_SECONDS}s"
        ) from error
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git exited {result.returncode}")
    rows = [line.split() for line in result.stdout.splitlines() if line.strip()]
    if (
        len(rows) != 1
        or len(rows[0]) != 2
        or rows[0][1] != MAIN_REF
        or not re.fullmatch(r"[0-9a-f]{40}", rows[0][0])
    ):
        raise RuntimeError(f"Upstream did not return one valid {MAIN_REF}")
    return rows[0][0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "upstream.json")
    args = parser.parse_args(argv)
    try:
        targets = read_targets(args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Manifest error: {error}", file=sys.stderr)
        return 2
    stale = failed = False
    for name, repository, pinned in targets:
        try:
            head = remote_head(repository)
        except (OSError, RuntimeError) as error:
            print(
                f"{name}: error pinned={pinned} head=unknown: {error}", file=sys.stderr
            )
            failed = True
            continue
        current = pinned == head
        stale = stale or not current
        print(
            f"{name}: {'current' if current else 'stale'} pinned={pinned} head={head}"
        )
    return 2 if failed else 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
