import sys
import time

import pytest

from proteinhunters.mpnn_native import MpnnNativeSession


def executable(tmp_path, body):
    path = tmp_path / "worker"
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o755)
    return path


def test_native_startup_timeout_closes_the_worker(tmp_path):
    worker = executable(tmp_path, "import time\ntime.sleep(30)\n")
    session = MpnnNativeSession(worker, tmp_path, timeout=0.1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        session.start()
    assert time.monotonic() - started < 5
    assert session.closed and session.process is None


def test_native_startup_preserves_the_error_message(tmp_path):
    worker = executable(
        tmp_path, 'import sys\nprint("missing checkpoint", file=sys.stderr)\n'
    )
    session = MpnnNativeSession(worker, tmp_path, timeout=2)
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        session.start()
    assert session.closed


@pytest.mark.parametrize("reply", ["GGG\n\n", ""])
def test_native_request_completion_and_stalled_response(tmp_path, reply):
    worker = executable(
        tmp_path,
        'import sys,time\nprint("ready", flush=True)\n'
        "for request in sys.stdin:\n"
        f"    sys.stdout.write({reply!r}); sys.stdout.flush()\n"
        "    time.sleep(30)\n",
    )
    session = MpnnNativeSession(worker, tmp_path, timeout=0.1)
    if reply:
        try:
            assert session.design(
                tmp_path / "input.pdb", samples=1, checkpoint="proteinmpnn_v_48_020.pt"
            ) == ["GGG"]
        finally:
            session.close()
    else:
        with pytest.raises(TimeoutError):
            session.design(
                tmp_path / "input.pdb", samples=1, checkpoint="proteinmpnn_v_48_020.pt"
            )
        assert session.closed and session.process is None
