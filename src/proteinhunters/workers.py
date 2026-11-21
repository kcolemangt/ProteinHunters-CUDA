"""Start independent workers concurrently; always reap both on failures."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def started_workers(folder, mpnn, timing, *, parallel=False):
    def start(worker, key):
        before = time.perf_counter()
        try:
            worker.start()
        finally:
            timing[key + "_startup_seconds"] = time.perf_counter() - before

    before = time.perf_counter()
    body_error = None
    try:
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(start, worker, key)
                    for worker, key in ((folder, "native"), (mpnn, "mpnn"))
                ]

                for future in futures:
                    future.result()
        else:
            start(folder, "native")
            start(mpnn, "mpnn")
        timing["startup_wall_seconds"] = time.perf_counter() - before
        try:
            yield folder, mpnn
        except BaseException as error:
            body_error = error
            raise
    finally:
        timing.setdefault("startup_wall_seconds", time.perf_counter() - before)
        cleanup_errors = []
        for worker, key in ((mpnn, "mpnn"), (folder, "native")):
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
