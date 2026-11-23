import pytest

from proteinhunters.workers import started_workers


class Worker:
    def __init__(self, fail=False):
        self.fail, self.closed, self.started = fail, False, False

    def start(self):
        self.started = True
        if self.fail:
            raise RuntimeError("startup failure")

    def close(self):
        self.closed = True


@pytest.mark.parametrize("parallel", [False, True])
def test_workers_clean_up_on_body_failure(parallel):
    first, second, timing = Worker(), Worker(), {}
    with (
        pytest.raises(ValueError),
        started_workers(first, second, timing, parallel=parallel),
    ):
        raise ValueError("failed design")
    assert first.closed and second.closed
    assert timing["startup_wall_seconds"] >= 0
    assert timing["native_shutdown_seconds"] >= 0


def test_parallel_start_failure_reaps_successful_worker():
    first, second = Worker(True), Worker()
    with pytest.raises(RuntimeError):
        with started_workers(first, second, {}, parallel=True):
            pytest.fail("must not execute after startup failure")
    assert first.closed and second.closed and second.started


@pytest.mark.parametrize("parallel", [False, True])
def test_native_redesign_does_not_start_the_unused_torch_worker(parallel):
    folder, torch, native, timing = Worker(), Worker(), Worker(), {}
    native.start()
    with started_workers(
        folder, torch, timing, parallel=parallel, start_mpnn=False, native_mpnn=native
    ):
        assert folder.started and native.started
        assert not torch.started
    assert folder.closed and torch.closed and native.closed
    assert timing["mpnn_startup_seconds"] == 0
    assert timing["mpnn_startup_policy"] == "deferred"
    assert timing["mpnn_native_shutdown_seconds"] >= 0


def test_deferred_torch_worker_can_start_for_a_late_fallback():
    folder, torch, native = Worker(), Worker(), Worker()
    with started_workers(folder, torch, {}, start_mpnn=False, native_mpnn=native):
        assert not torch.started
        torch.start()
        assert torch.started
    assert folder.closed and torch.closed and native.closed


def test_startup_error_is_preserved_when_cleanup_also_fails():
    class Broken(Worker):
        def close(self):
            self.closed = True
            raise OSError("cleanup failure")

    folder, torch, native = Broken(True), Worker(), Worker()
    with pytest.raises(RuntimeError, match="startup failure"):
        with started_workers(folder, torch, {}, native_mpnn=native):
            pytest.fail("startup failure must not reach the design")
    assert folder.closed and torch.closed and native.closed


def test_shutdown_failure_still_reaps_other_worker():
    first, second = Worker(), Worker()

    def fail_close():
        second.closed = True
        raise RuntimeError("close failure")

    second.close = fail_close
    with pytest.raises(RuntimeError, match="close failure"):
        with started_workers(first, second, {}):
            pass
    assert first.closed and second.closed


def test_a_rotation_s_partner_towers_are_closed_too():
    """started_workers closes the SEARCH model's session only. A rotation holds one
    resident tower per distinct model, and nothing else shut the partners down: 26 of
    them survived a scan as PPID-1 orphans holding 157 GB across four A100s, which is why
    six rotation jobs then deferred for want of room. generate.main() closes every entry
    in `folders` in its finally block; this pins that contract."""
    search, partner_a, partner_b, mpnn = Worker(), Worker(), Worker(), Worker()
    folders = {"esmfold2": search, "intellifold2": partner_a, "alphafold3": partner_b}
    folder = folders["esmfold2"]
    timing = {}
    try:
        with started_workers(folder, mpnn, timing):
            pass
    finally:
        for _, session in folders.items():
            if session is not folder:
                try:
                    session.close()
                except Exception:
                    pass
    assert search.closed, "search model must be closed by started_workers"
    assert partner_a.closed and partner_b.closed, (
        "rotation partners must also be closed"
    )


def test_closing_one_partner_does_not_strand_the_others():
    """A close() that raises must not leave the remaining towers resident."""

    class Stubborn(Worker):
        def close(self):
            raise RuntimeError("close failed")

    search, bad, good = Worker(), Stubborn(), Worker()
    folders = {"a": search, "b": bad, "c": good}
    folder = folders["a"]
    for _, session in folders.items():
        if session is not folder:
            try:
                session.close()
            except Exception:
                pass
    assert good.closed, "a failing close must not prevent the next tower being reaped"


class DyingWorker:
    """A worker whose process is gone: the fold fails, and so does closing it."""

    def __init__(self, name, close_error=None):
        self.name = name
        self.close_error = close_error
        self.closed = False

    def start(self):
        pass

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def test_worker_dying_mid_fold_reports_the_fold_error_not_the_close_error():
    """A dead worker usually fails to close too; the close error must not mask the cause."""
    native = DyingWorker("native", OSError("cannot close a dead worker"))
    mpnn = DyingWorker("mpnn")
    timing = {}
    fold_error = RuntimeError("native worker died mid-fold")
    try:
        with started_workers(native, mpnn, timing):
            raise fold_error
    except BaseException as error:
        seen = error
    assert seen is fold_error
    assert native.closed and mpnn.closed
    assert any("cannot close a dead worker" in e for e in timing["cleanup_errors"])


def test_disk_exhaustion_mid_fold_propagates_enospc():
    import errno

    native, mpnn = DyingWorker("native"), DyingWorker("mpnn")
    timing = {}
    enospc = OSError(errno.ENOSPC, "No space left on device")
    try:
        with started_workers(native, mpnn, timing):
            raise enospc
    except OSError as error:
        seen = error
    # the SAME exception object, not a replacement carrying the same errno
    assert seen is enospc and seen.errno == errno.ENOSPC
    assert native.closed and mpnn.closed
    assert "cleanup_errors" not in timing


def test_close_failure_still_raises_when_the_body_succeeded():
    """The body-failed carve-out must not swallow a genuine shutdown fault."""
    native = DyingWorker("native", OSError("shutdown fault"))
    mpnn = DyingWorker("mpnn")
    timing = {}
    try:
        with started_workers(native, mpnn, timing):
            pass
    except OSError as error:
        seen = error
    assert "shutdown fault" in str(seen)
    assert native.closed and mpnn.closed


def test_start_failure_does_not_trip_the_body_error_bookkeeping():
    """body_error must exist before start() can raise, or finally dies with NameError."""

    class BadStart(DyingWorker):
        def start(self):
            raise RuntimeError("worker refused to start")

    native, mpnn = BadStart("native"), DyingWorker("mpnn")
    timing = {}
    try:
        with started_workers(native, mpnn, timing):
            raise AssertionError("body must not run")
    except RuntimeError as error:
        seen = error
    assert "refused to start" in str(seen)
    assert mpnn.closed


def test_predict_read_handles_the_gzipped_export(tmp_path):
    """The dedup pass gzips cycle exports; re-scoring must still find them."""
    import gzip
    import json as _json

    from proteinhunters.workflows.predict import read

    payload = {"sequences": [{"protein": {"id": "A", "sequence": "AAA"}}]}
    packed = tmp_path / "prediction_input.json.gz"
    with gzip.open(packed, "wt") as handle:
        handle.write(_json.dumps(payload))
    assert read(tmp_path / "prediction_input.json") == payload


def test_predict_read_prefers_the_plain_file_when_both_exist(tmp_path):
    import gzip
    import json as _json

    from proteinhunters.workflows.predict import read

    plain = tmp_path / "configuration.json"
    plain.write_text(_json.dumps({"which": "plain"}))
    with gzip.open(tmp_path / "configuration.json.gz", "wt") as handle:
        handle.write(_json.dumps({"which": "packed"}))
    assert read(plain) == {"which": "plain"}


def test_predict_read_still_raises_when_neither_form_exists(tmp_path):
    from proteinhunters.workflows.predict import read

    with pytest.raises(FileNotFoundError):
        read(tmp_path / "absent.json")
