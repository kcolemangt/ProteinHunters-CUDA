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


# The native source is in a separate, not-yet-public repository, so the common
# first experience of this project is a clone that is refused. These cover what
# that does: it must not hang on a credential prompt, must not surface as a bare
# exit status, and must not leave a half-checkout behind.


def test_a_refused_clone_explains_itself_and_leaves_nothing(native, monkeypatch):
    _, manifest, source = native
    data = json.loads(manifest.read_text())
    data["repository"] = "https://github.invalid/private/native.git"
    manifest.write_text(json.dumps(data))

    def refuse(command, **kwargs):
        assert command[:2] == ["git", "clone"]
        return subprocess.CompletedProcess(
            command,
            128,
            stderr="fatal: could not read Username for 'https://github.invalid': "
            "terminal prompts disabled\n",
        )

    monkeypatch.setattr(setup.subprocess, "run", refuse)
    with pytest.raises(RuntimeError, match="No access to the pinned native source"):
        setup.prepare(manifest, fetch=True)
    assert not source.exists()


def test_the_clone_refuses_credential_prompts(native, monkeypatch):
    """Without this the setup script hangs on `Username for 'https://github.com':`.

    A hang is worse than a failure here: it gives the reader nothing to search
    for and no exit status to act on.
    """
    seen = {}

    def capture(command, **kwargs):
        seen.update(kwargs.get("env") or {})
        return subprocess.CompletedProcess(command, 128, stderr="boom")

    monkeypatch.setattr(setup.subprocess, "run", capture)
    _, manifest, _ = native
    with pytest.raises(RuntimeError):
        setup.prepare(manifest, fetch=True)
    assert seen.get("GIT_TERMINAL_PROMPT") == "0"
    assert "BatchMode=yes" in seen.get("GIT_SSH_COMMAND", "")


# Explicit ids: pytest derives one from the value, and these values carry
# quotes and colons. The derived id is not what `pytest <id>` will then match,
# so the suite collected but could not be re-selected test by test - which the
# isolation job in CI is precisely what catches.
@pytest.mark.parametrize(
    "stderr",
    [
        "remote: Repository not found.",
        "fatal: Authentication failed for 'https://github.com/x/y.git'",
        "git@github.com: Permission denied (publickey).",
        "fatal: could not read Username for 'https://github.com'",
    ],
    ids=["not-found", "auth-failed", "publickey-denied", "username-prompt"],
)
def test_access_refusals_are_classified_as_access_refusals(stderr):
    message = setup._clone_failure("https://example.invalid/native.git", stderr)
    assert "No access to the pinned native source" in message
    assert stderr.strip() in message


def test_a_failed_fetch_leaves_no_empty_native_directory(tmp_path, monkeypatch):
    """An empty native/ is worse than none: it looks like a complete checkout.

    `layout.root()` treats native/ as one of the two markers of a checkout, so
    a leftover empty one makes the CLIs resolve conventional paths to a binary
    that was never fetched. The clean "fetch the source first" error is then
    replaced by a traceback from deep inside a run.
    """
    manifest = tmp_path / "upstream.json"
    manifest.write_text(
        json.dumps(
            {
                "repository": "https://github.invalid/private/native.git",
                "commit": "0" * 40,
                "tree": "1" * 40,
                "source_directory": "native/runtime",
            }
        )
    )

    def refuse(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, stderr="Repository not found.")

    monkeypatch.setattr(setup.subprocess, "run", refuse)
    with pytest.raises(RuntimeError):
        setup.prepare(manifest, fetch=True)
    assert not (tmp_path / "native").exists(), "a failed fetch left native/ behind"


def test_a_failed_fetch_keeps_a_native_directory_it_did_not_create(
    tmp_path, monkeypatch
):
    """Only clean up what this call made; native/ may hold other checkouts."""
    manifest = tmp_path / "upstream.json"
    manifest.write_text(
        json.dumps(
            {
                "repository": "https://github.invalid/private/native.git",
                "commit": "0" * 40,
                "tree": "1" * 40,
                "source_directory": "native/runtime",
            }
        )
    )
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "LigandMPNN").mkdir()

    def refuse(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, stderr="Repository not found.")

    monkeypatch.setattr(setup.subprocess, "run", refuse)
    with pytest.raises(RuntimeError):
        setup.prepare(manifest, fetch=True)
    assert (tmp_path / "native" / "LigandMPNN").is_dir()


def test_an_unrelated_clone_failure_is_not_blamed_on_access():
    """Telling someone to authenticate when the disk is full sends them nowhere."""
    message = setup._clone_failure(
        "https://example.invalid/native.git", "fatal: write error: No space left"
    )
    assert "No access" not in message
    assert "No space left" in message
