import sys
import time

import pytest
from budgets import PATIENT

from proteinhunters.mpnn_native import MpnnNativeSession


def executable(tmp_path, body):
    path = tmp_path / "worker"
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o755)
    return path


# How long the stand-in worker blocks for. start() must refuse on its own
# budget rather than wait this out, and the bound below is expressed against it
# rather than against a number chosen by eye: anything that scales the clock
# scales both, so the assertion keeps its meaning instead of becoming a latency
# measurement that a slow machine fails.
WORKER_BLOCKS_FOR = 30


def test_native_startup_timeout_closes_the_worker(tmp_path):
    worker = executable(tmp_path, f"import time\ntime.sleep({WORKER_BLOCKS_FOR})\n")
    session = MpnnNativeSession(worker, tmp_path, timeout=0.1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        session.start()
    assert time.monotonic() - started < WORKER_BLOCKS_FOR
    assert session.closed and session.process is None


def test_native_startup_preserves_the_error_message(tmp_path):
    worker = executable(
        tmp_path, 'import sys\nprint("missing checkpoint", file=sys.stderr)\n'
    )
    session = MpnnNativeSession(worker, tmp_path, timeout=PATIENT)
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        session.start()
    assert session.closed


def responder(tmp_path, reply):
    return executable(
        tmp_path,
        'import sys,time\nprint("ready", flush=True)\n'
        "for request in sys.stdin:\n"
        f"    sys.stdout.write({reply!r}); sys.stdout.flush()\n"
        "    time.sleep(30)\n",
    )


def design(session, tmp_path):
    return session.design(
        tmp_path / "input.pdb", samples=1, checkpoint="proteinmpnn_v_48_020.pt"
    )


def test_native_request_completion(tmp_path):
    session = MpnnNativeSession(
        responder(tmp_path, "GGG\n\n"), tmp_path, timeout=PATIENT
    )
    try:
        assert design(session, tmp_path) == ["GGG"]
    finally:
        session.close()


def test_native_scored_response(tmp_path):
    session = MpnnNativeSession(
        responder(tmp_path, "GGG\t0.82\n\n"), tmp_path, timeout=PATIENT
    )
    try:
        assert session.design(
            tmp_path / "input.pdb",
            samples=1,
            checkpoint="proteinmpnn_v_48_020.pt",
            scored=True,
        ) == [("GGG", 0.82)]
    finally:
        session.close()


def test_native_stalled_response_times_out(tmp_path):
    """The response deadline is the assertion, so only it is short.

    `timeout` governs startup as well as the reply, so constructing the session
    with a tight one makes startup race the interpreter and raise a startup
    RuntimeError instead of the TimeoutError this is about. Start patiently,
    then tighten.
    """
    session = MpnnNativeSession(responder(tmp_path, ""), tmp_path, timeout=PATIENT)
    session.start()
    session.timeout = 0.1
    with pytest.raises(TimeoutError):
        design(session, tmp_path)
    assert session.closed and session.process is None
