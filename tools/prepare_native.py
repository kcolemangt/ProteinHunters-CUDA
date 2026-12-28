"""Fetch and verify the complete native fork pinned by upstream.json."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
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


IN_TREE_REQUIRED = (
    "build.sh",
    "LICENSE",
    "grad/design_server.cu",
    "grad/ef2_design_server.cu",
    "cpp/featurise/standalone.cpp",
    "cpp/LICENSE",
    "cpp/UPSTREAM_SOURCE.json",
)


def _verify_in_tree(source, manifest):
    if not source.is_dir():
        raise RuntimeError(f"In-tree native source directory is missing: {source}")
    missing = [rel for rel in IN_TREE_REQUIRED if not (source / rel).is_file()]
    if missing:
        raise RuntimeError(
            "In-tree native source is incomplete; missing: " + ", ".join(missing)
        )
    cpp_pin = manifest.get("upstream", {}).get("dependencies", {}).get("cpp")
    if cpp_pin:
        cpp_meta = json.loads((source / "cpp/UPSTREAM_SOURCE.json").read_text())
        if cpp_meta.get("repository") != cpp_pin.get("repository") or cpp_meta.get(
            "commit"
        ) != cpp_pin.get("commit"):
            raise RuntimeError(
                "In-tree native cpp/UPSTREAM_SOURCE.json does not match upstream.json"
            )
    return source


def _verify_overlay_tree(source, expected_tree):
    if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source:
        raise RuntimeError("Native source must be its own Git checkout")
    if git(source, "rev-parse", "HEAD^{tree}") != expected_tree:
        raise RuntimeError("Native source tree does not match upstream.json")
    changes = git(source, "status", "--porcelain", "--untracked-files=all")
    if changes:
        raise RuntimeError(
            "Native source has uncommitted or untracked changes:\n" + changes
        )


def _fetch_overlay(root, manifest, source):
    """Clone pinned public upstream colabfold-cuda + colabfold-cpp and apply native_overlay."""
    overlay = manifest["overlay"]
    cuda_patch = root / overlay["cuda_patch"]
    cpp_patch = root / overlay["cpp_patch"]
    files_dir = root / overlay["files_directory"]
    expected_tree = overlay["result_tree"]
    if not re.fullmatch(r"[0-9a-f]{40}", expected_tree):
        raise ValueError("Overlay result_tree must be a full Git object ID")
    if (
        hashlib.sha256(cuda_patch.read_bytes()).hexdigest()
        != overlay["cuda_patch_sha256"]
    ):
        raise ValueError("Overlay cuda.patch SHA-256 mismatch")
    if (
        hashlib.sha256(cpp_patch.read_bytes()).hexdigest()
        != overlay["cpp_patch_sha256"]
    ):
        raise ValueError("Overlay cpp.patch SHA-256 mismatch")

    upstream = manifest["upstream"]
    cpp_dep = upstream["dependencies"]["cpp"]
    cuda_repo, cuda_pin = upstream["repository"], upstream["commit"]
    cpp_repo, cpp_pin = cpp_dep["repository"], cpp_dep["commit"]
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (cuda_pin, cpp_pin)):
        raise ValueError("Upstream CUDA and CPP commits must be full Git object IDs")

    with tempfile.TemporaryDirectory(
        prefix=".native-overlay-", dir=source.parent
    ) as temp:
        checkout = Path(temp) / "checkout"
        clone = subprocess.run(
            ["git", "clone", "--no-checkout", cuda_repo, str(checkout)],
            check=False,
            env={**os.environ, **NO_PROMPT},
            text=True,
            stderr=subprocess.PIPE,
        )
        if clone.returncode:
            raise RuntimeError(_clone_failure(cuda_repo, clone.stderr))
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--quiet", "--detach", cuda_pin],
            check=True,
        )
        cpp_dir = checkout / cpp_dep.get("vendored_directory", "cpp")
        if cpp_dir.exists():
            shutil.rmtree(cpp_dir)
        clone_cpp = subprocess.run(
            ["git", "clone", "--no-checkout", cpp_repo, str(cpp_dir)],
            check=False,
            env={**os.environ, **NO_PROMPT},
            text=True,
            stderr=subprocess.PIPE,
        )
        if clone_cpp.returncode:
            raise RuntimeError(_clone_failure(cpp_repo, clone_cpp.stderr))
        subprocess.run(
            ["git", "-C", str(cpp_dir), "checkout", "--quiet", "--detach", cpp_pin],
            check=True,
        )
        shutil.rmtree(cpp_dir / ".git")
        gitmodules = checkout / ".gitmodules"
        if gitmodules.exists():
            gitmodules.unlink()
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "apply",
                "--whitespace=nowarn",
                str(cuda_patch),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "apply",
                "--whitespace=nowarn",
                "--directory=" + cpp_dep.get("vendored_directory", "cpp"),
                str(cpp_patch),
            ],
            check=True,
        )
        file_map = overlay.get("file_map") or {}
        for src in sorted(files_dir.rglob("*")):
            if src.is_file():
                rel = src.relative_to(files_dir).as_posix()
                dst = checkout / file_map.get(rel, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        subprocess.run(
            ["git", "-C", str(checkout), "rm", "--cached", "-q", "cpp"],
            check=False,
        )
        git(checkout, "add", "--force", "--all")
        actual_tree = git(checkout, "write-tree")
        if actual_tree != expected_tree:
            raise ValueError(
                "Patched native source tree does not match upstream.json "
                f"(got {actual_tree}, expected {expected_tree})"
            )
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "-c",
                "user.name=ProteinHunters Setup",
                "-c",
                "user.email=setup@proteinhunters.local",
                "commit",
                "-q",
                "-m",
                "Apply ProteinHunters-CUDA native overlay",
            ],
            check=True,
        )
        _verify_overlay_tree(checkout, expected_tree)
        checkout.rename(source)
    _verify_overlay_tree(source, expected_tree)
    return source


def prepare(manifest_path=ROOT / "upstream.json", *, source=None, fetch=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    source = Path(
        source or manifest_path.parent / manifest["source_directory"]
    ).resolve()
    if manifest.get("in_tree"):
        return _verify_in_tree(source, manifest)
    if manifest.get("overlay"):
        expected_tree = manifest["overlay"]["result_tree"]
        if not source.exists():
            if not fetch:
                raise RuntimeError(
                    "Native source is missing. Run python tools/prepare_native.py --fetch"
                )
            made = []
            for parent in (source.parent, *source.parent.parents):
                if parent.exists():
                    break
                made.append(parent)
            source.parent.mkdir(parents=True, exist_ok=True)
            try:
                return _fetch_overlay(manifest_path.parent, manifest, source)
            except BaseException:
                for parent in made:
                    with contextlib.suppress(OSError):
                        parent.rmdir()
                raise
        _verify_overlay_tree(source, expected_tree)
        return source
    pin, tree = manifest["commit"], manifest["tree"]
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (pin, tree)):
        raise ValueError("Native commit and tree must be full Git object IDs")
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
            if manifest.get("bundled_source"):
                return _restore_bundle(manifest_path.parent, manifest, source)
            return _fetch(manifest, source, pin, tree)
        except BaseException:
            for parent in made:
                with contextlib.suppress(OSError):
                    parent.rmdir()  # only ever removes it while it is empty
            raise
    verify(source, pin, tree)
    return source


def _restore_bundle(root, manifest, source):
    """Restore a one-commit checkout from the shipped, verified source export.

    Only regular files and directories are accepted. Extracting files ourselves
    avoids tar's links and special files, including on Python versions predating
    extraction filters. Verification happens before the checkout is moved into
    place; an invalid bundle never falls back to an unverified network fetch.
    """
    bundle = manifest["bundled_source"]
    archive = root / bundle["archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != bundle["sha256"]:
        raise ValueError("Bundled native source SHA-256 mismatch")
    commit = (root / bundle["commit_object"]).read_bytes()
    header = f"commit {len(commit)}\0".encode()
    if hashlib.sha1(header + commit).hexdigest() != manifest["commit"]:
        raise ValueError("Bundled native commit object does not match upstream.json")
    with tempfile.TemporaryDirectory(
        prefix=".native-bundle-", dir=source.parent
    ) as tmp:
        checkout = Path(tmp) / "checkout"
        checkout.mkdir()
        seen, total = set(), 0
        with tarfile.open(archive, "r:gz") as stream:
            for member in stream:
                parts = Path(member.name).parts
                if (
                    not parts
                    or Path(member.name).is_absolute()
                    or any(part in ("..", ".git") for part in parts)
                    or member.name in seen
                    or not (member.isdir() or member.isfile())
                ):
                    raise ValueError("Unsafe bundled source member: " + member.name)
                seen.add(member.name)
                total += member.size
                if total > 128 * 1024 * 1024:
                    raise ValueError("Bundled native source exceeds 128 MiB")
                destination = checkout / member.name
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with stream.extractfile(member) as content:
                        destination.write_bytes(content.read())
                    destination.chmod(0o755 if member.mode & 0o111 else 0o644)
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        git(checkout, "config", "core.autocrlf", "false")
        git(checkout, "config", "core.filemode", "true")
        git(checkout, "add", "--force", "--all")
        if git(checkout, "write-tree") != manifest["tree"]:
            raise ValueError("Bundled native source tree does not match upstream.json")
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "hash-object",
                "-w",
                "-t",
                "commit",
                "--stdin",
            ],
            input=commit,
            stdout=subprocess.PIPE,
            check=True,
        )
        # The export intentionally omits history. Mark this exact commit shallow
        # so ordinary Git operations do not try to walk its absent parent.
        (checkout / ".git" / "shallow").write_text(manifest["commit"] + "\n")
        git(checkout, "update-ref", "HEAD", manifest["commit"])
        verify(checkout, manifest["commit"], manifest["tree"])
        checkout.rename(source)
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
