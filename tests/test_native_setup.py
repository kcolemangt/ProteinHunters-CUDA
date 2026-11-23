"""The pinned native source can be fetched without hidden local files."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "prepare_native", Path(__file__).resolve().parents[1] / "tools/prepare_native.py"
)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


# prepare_native.py clones the pinned source, so these need a real git. Without
# one they raised FileNotFoundError from inside a fixture, which pytest reports
# as six errors rather than as "this needs a tool you do not have" - found by
# running the suite in an Alpine image, which ships no git.
pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git is not installed"
)


@pytest.fixture
def native(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")
    git(origin, "config", "user.name", "Setup test")
    git(origin, "config", "user.email", "setup@example.invalid")
    (origin / ".gitignore").write_text("*.bin\n")
    (origin / "worker.cu").write_text("int main() { return 0; }\n")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "Initial native source")
    manifest = tmp_path / "upstream.json"
    manifest.write_text(
        json.dumps(
            {
                "repository": str(origin),
                "commit": git(origin, "rev-parse", "HEAD"),
                "tree": git(origin, "rev-parse", "HEAD^{tree}"),
                "source_directory": "native/runtime",
            }
        )
    )
    return origin, manifest, tmp_path / "native/runtime"


def test_fetch_and_repeat_verification(native):
    _, manifest, source = native
    assert setup.prepare(manifest, fetch=True) == source
    assert (source / "worker.cu").is_file()
    assert setup.prepare(manifest, fetch=True) == source
    (source / "weights.bin").write_bytes(b"local generated weights")
    setup.prepare(manifest)


def test_missing_source_explains_the_setup_command(native):
    _, manifest, source = native
    with pytest.raises(RuntimeError, match="--fetch"):
        setup.prepare(manifest)
    assert not source.exists()


@pytest.mark.parametrize("new_file", [False, True])
def test_local_source_changes_are_preserved_and_refused(native, new_file):
    _, manifest, source = native
    setup.prepare(manifest, fetch=True)
    edited = source / ("extra.cu" if new_file else "worker.cu")
    edited.write_text("local work\n")
    with pytest.raises(RuntimeError, match="uncommitted or untracked"):
        setup.prepare(manifest, fetch=True)
    assert edited.read_text() == "local work\n"


def test_wrong_commit_is_never_silently_checked_out(native):
    _, manifest, source = native
    setup.prepare(manifest, fetch=True)
    git(
        source,
        "-c",
        "user.name=Setup test",
        "-c",
        "user.email=setup@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "Local commit",
    )
    head = git(source, "rev-parse", "HEAD")
    with pytest.raises(RuntimeError, match="pin mismatch"):
        setup.prepare(manifest, fetch=True)
    assert git(source, "rev-parse", "HEAD") == head


def test_wrong_tree_leaves_no_partial_checkout(native):
    _, manifest, source = native
    data = json.loads(manifest.read_text())
    data["tree"] = "0" * 40
    manifest.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="tree does not match"):
        setup.prepare(manifest, fetch=True)
    assert not source.exists()
