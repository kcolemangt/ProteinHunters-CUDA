"""A source distribution must build without access to the private fork."""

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

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


@pytest.fixture
def bundled(tmp_path):
    shutil.copyfile(ROOT / "upstream.json", tmp_path / "upstream.json")
    shutil.copytree(ROOT / "vendor", tmp_path / "vendor")
    return tmp_path / "upstream.json", tmp_path / "native" / "colabfold-cuda"


def test_shipped_bundle_restores_exact_pin_offline_and_preserves_local_work(
    bundled, monkeypatch
):
    manifest, source = bundled
    run = setup.subprocess.run

    def offline(command, **kwargs):
        assert "clone" not in command and "fetch" not in command
        return run(command, **kwargs)

    monkeypatch.setattr(setup.subprocess, "run", offline)
    assert setup.prepare(manifest, fetch=True) == source
    assert (source / "LICENSE").read_bytes() == (
        ROOT / "licenses/colabfold-cuda.txt"
    ).read_bytes()
    assert setup.prepare(manifest) == source
    assert (
        subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "--is-shallow-repository"],
            text=True,
        ).strip()
        == "true"
    )
    edited = source / "build.sh"
    edited.write_text("local work\n")
    with pytest.raises(RuntimeError, match="uncommitted or untracked"):
        setup.prepare(manifest, fetch=True)
    assert edited.read_text() == "local work\n"


@pytest.mark.parametrize("damage", ["archive", "commit", "tree"])
def test_corrupt_bundle_fails_without_leaving_partial_source(bundled, damage):
    manifest_path, source = bundled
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
def test_archive_members_cannot_escape_or_replace_git_metadata(bundled, member_kind):
    manifest_path, source = bundled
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
