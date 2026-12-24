"""Verify the native_overlay manifest, checksums, and legacy bundle security invariants."""

import gzip
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_bundled_native", ROOT / "tools" / "prepare_native.py"
)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def test_native_overlay_manifest_and_patch_checksums_match():
    manifest = ROOT / "upstream.json"
    data = json.loads(manifest.read_text())
    overlay = data["overlay"]
    cuda_patch = ROOT / overlay["cuda_patch"]
    cpp_patch = ROOT / overlay["cpp_patch"]
    files_dir = ROOT / overlay["files_directory"]
    assert (
        hashlib.sha256(cuda_patch.read_bytes()).hexdigest()
        == overlay["cuda_patch_sha256"]
    )
    assert (
        hashlib.sha256(cpp_patch.read_bytes()).hexdigest()
        == overlay["cpp_patch_sha256"]
    )
    assert (files_dir / "grad/design_server.cu").is_file()
    assert (files_dir / "grad/ef2_design_server.cu").is_file()
    assert (files_dir / "mpnn/src/mpnn.cu").is_file()
    assert (files_dir / "allatom/src/design_soft.cuh").is_file()
    assert (files_dir / "cpp/featurise/retained_input.h").is_file()
    cpp_pin = json.loads((files_dir / "cpp/UPSTREAM_SOURCE.json").read_text())
    dep = data["upstream"]["dependencies"]["cpp"]
    assert cpp_pin["repository"] == dep["repository"]
    assert cpp_pin["commit"] == dep["commit"]


def test_overlay_apply_on_local_upstream_repos_verifies_tree_and_preserves_edits(
    tmp_path,
):
    if shutil.which("git") is None:
        pytest.skip("git is required")
    cuda_origin = tmp_path / "cuda-origin"
    cpp_origin = tmp_path / "cpp-origin"
    for repo in (cuda_origin, cpp_origin):
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.name", "Test"], check=True
        )
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.email", "t@example.invalid"],
            check=True,
        )
    (cuda_origin / "build.sh").write_text("#!/bin/sh\necho base\n")
    subprocess.run(["git", "-C", str(cuda_origin), "add", "."], check=True)
    subprocess.run(["git", "-C", str(cuda_origin), "commit", "-qm", "base"], check=True)
    cuda_pin = setup.git(cuda_origin, "rev-parse", "HEAD")

    (cpp_origin / "featurise.h").write_text("// base cpp\n")
    subprocess.run(["git", "-C", str(cpp_origin), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(cpp_origin), "commit", "-qm", "base cpp"], check=True
    )
    cpp_pin = setup.git(cpp_origin, "rev-parse", "HEAD")

    work = tmp_path / "project"
    overlay = work / "native_overlay"
    (overlay / "files" / "grad").mkdir(parents=True)
    (overlay / "files" / "grad" / "design_server.cu").write_text(
        "int main(){return 0;}\n"
    )

    (cuda_origin / "build.sh").write_text("#!/bin/sh\necho patched\n")
    cuda_patch_bytes = subprocess.check_output(["git", "-C", str(cuda_origin), "diff"])
    subprocess.run(
        ["git", "-C", str(cuda_origin), "checkout", "--", "build.sh"], check=True
    )
    (overlay / "cuda.patch").write_bytes(cuda_patch_bytes)

    (cpp_origin / "featurise.h").write_text("// patched cpp\n")
    cpp_patch_bytes = subprocess.check_output(["git", "-C", str(cpp_origin), "diff"])
    subprocess.run(
        ["git", "-C", str(cpp_origin), "checkout", "--", "featurise.h"], check=True
    )
    (overlay / "cpp.patch").write_bytes(cpp_patch_bytes)

    # First run with wrong tree fails cleanly without leaving native/ behind
    manifest_data = {
        "overlay": {
            "directory": "native_overlay",
            "cuda_patch": "native_overlay/cuda.patch",
            "cuda_patch_sha256": hashlib.sha256(cuda_patch_bytes).hexdigest(),
            "cpp_patch": "native_overlay/cpp.patch",
            "cpp_patch_sha256": hashlib.sha256(cpp_patch_bytes).hexdigest(),
            "files_directory": "native_overlay/files",
            "result_tree": "0" * 40,
        },
        "source_directory": "native/colabfold-cuda",
        "upstream": {
            "repository": str(cuda_origin),
            "commit": cuda_pin,
            "dependencies": {
                "cpp": {
                    "repository": str(cpp_origin),
                    "commit": cpp_pin,
                    "vendored_directory": "cpp",
                }
            },
        },
    }
    manifest = work / "upstream.json"
    manifest.write_text(json.dumps(manifest_data))
    with pytest.raises(ValueError, match="does not match"):
        setup.prepare(manifest, fetch=True)
    assert not (work / "native").exists()

    # Compute exact tree by staging the expected result in a scratch dir
    scratch = tmp_path / "expected"
    scratch.mkdir()
    subprocess.run(["git", "-C", str(scratch), "init", "-q"], check=True)
    (scratch / "build.sh").write_text("#!/bin/sh\necho patched\n")
    (scratch / "cpp").mkdir()
    (scratch / "cpp" / "featurise.h").write_text("// patched cpp\n")
    (scratch / "grad").mkdir()
    (scratch / "grad" / "design_server.cu").write_text("int main(){return 0;}\n")
    subprocess.run(["git", "-C", str(scratch), "add", "--all"], check=True)
    manifest_data["overlay"]["result_tree"] = setup.git(scratch, "write-tree")
    manifest.write_text(json.dumps(manifest_data))

    source = setup.prepare(manifest, fetch=True)
    assert source == (work / "native" / "colabfold-cuda").resolve()
    assert "patched" in (source / "build.sh").read_text()
    assert "patched cpp" in (source / "cpp" / "featurise.h").read_text()
    assert (source / "grad" / "design_server.cu").is_file()
    assert setup.prepare(manifest) == source

    (source / "build.sh").write_text("local edit\n")
    with pytest.raises(RuntimeError, match="uncommitted or untracked"):
        setup.prepare(manifest, fetch=True)
    assert (source / "build.sh").read_text() == "local edit\n"


@pytest.fixture
def synthetic_bundle(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is required")
    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "-C", str(origin), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "config", "user.name", "Bundle test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(origin), "config", "user.email", "bundle@example.invalid"],
        check=True,
    )
    (origin / "build.sh").write_text("#!/bin/sh\necho ok\n")
    subprocess.run(["git", "-C", str(origin), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-qm", "Synthetic native"], check=True
    )
    commit_id = setup.git(origin, "rev-parse", "HEAD")
    tree_id = setup.git(origin, "rev-parse", "HEAD^{tree}")
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(origin), "archive", "--format=tar", commit_id]
    )
    commit_bytes = subprocess.check_output(
        ["git", "-C", str(origin), "cat-file", "commit", commit_id]
    )
    work = tmp_path / "work"
    vendor = work / "vendor"
    vendor.mkdir(parents=True)
    archive_path = vendor / "source.tar.gz"
    with archive_path.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as out:
            out.write(archive_bytes)
    commit_path = vendor / "source.commit"
    commit_path.write_bytes(commit_bytes)
    manifest_path = work / "upstream.json"
    manifest_path.write_text(
        json.dumps(
            {
                "repository": "https://example.invalid/native.git",
                "commit": commit_id,
                "tree": tree_id,
                "source_directory": "native/colabfold-cuda",
                "bundled_source": {
                    "archive": "vendor/source.tar.gz",
                    "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                    "commit_object": "vendor/source.commit",
                },
            }
        )
    )
    return manifest_path, work / "native" / "colabfold-cuda"


@pytest.mark.parametrize("damage", ["archive", "commit", "tree"])
def test_corrupt_bundle_fails_without_leaving_partial_source(synthetic_bundle, damage):
    manifest_path, source = synthetic_bundle
    data = json.loads(manifest_path.read_text())
    if damage == "tree":
        data["tree"] = "0" * 40
        manifest_path.write_text(json.dumps(data))
    else:
        key = "archive" if damage == "archive" else "commit_object"
        path = manifest_path.parent / data["bundled_source"][key]
        path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match=r"mismatch|does not match"):
        setup.prepare(manifest_path, fetch=True)
    assert not source.exists()
    assert not source.parent.exists()


@pytest.mark.parametrize("member_kind", ["parent", "absolute", "symlink", "git"])
def test_archive_members_cannot_escape_or_replace_git_metadata(
    synthetic_bundle, member_kind
):
    manifest_path, source = synthetic_bundle
    data = json.loads(manifest_path.read_text())
    path = manifest_path.parent / data["bundled_source"]["archive"]
    names = {"parent": "../../escaped", "absolute": "/escaped", "git": ".git/config"}
    member = tarfile.TarInfo(names.get(member_kind, "link"))
    member.size = 1
    if member_kind == "symlink":
        member.type = tarfile.SYMTYPE
        member.linkname = "../../escaped"
    with tarfile.open(path, "w:gz") as archive:
        archive.addfile(member, io.BytesIO(b"x"))
    data["bundled_source"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unsafe bundled source member"):
        setup.prepare(manifest_path, fetch=True)
    assert not source.exists()
    assert not (manifest_path.parent / "escaped").exists()
