"""Start independent workers concurrently; always reap both on failures."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def started_workers(
    folder, mpnn, timing, *, parallel=False, start_mpnn=True, native_mpnn=None
):
    def start(worker, key):
        before = time.perf_counter()
        try:
            worker.start()
        finally:
            timing[key + "_startup_seconds"] = time.perf_counter() - before

    before = time.perf_counter()
    body_error = None
    try:
        workers = [(folder, "native")]
        if start_mpnn:
            workers.append((mpnn, "mpnn"))
        else:
            timing["mpnn_startup_seconds"] = 0.0
        timing["mpnn_startup_policy"] = "eager" if start_mpnn else "deferred"
        if parallel and len(workers) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(start, worker, key) for worker, key in workers]

                for future in futures:
                    future.result()
        else:
            for worker, key in workers:
                start(worker, key)
        timing["startup_wall_seconds"] = time.perf_counter() - before
        yield folder, mpnn
    except BaseException as error:
        body_error = error
        raise
    finally:
        timing.setdefault("startup_wall_seconds", time.perf_counter() - before)
        cleanup_errors = []
        cleanup = [(mpnn, "mpnn"), (folder, "native")]
        if native_mpnn is not None:
            cleanup.append((native_mpnn, "mpnn_native"))
        for worker, key in cleanup:
            before_close = time.perf_counter()
            try:
                worker.close()
            except BaseException as error:
                cleanup_errors.append(error)
            finally:
                timing[key + "_shutdown_seconds"] = time.perf_counter() - before_close
        if cleanup_errors:
            timing["cleanup_errors"] = [repr(e) for e in cleanup_errors]

            if body_error is None:
                raise cleanup_errors[0]
