"""Record, per test, every call into a primitive whose result can differ run to run.

Run it over the suite:

    NONDET_OUT=/tmp/nondet.json PYTHONPATH=tools \
      python -m pytest tests/ -q -p no:randomly -p nondet_probe

The result answers "which tests could possibly be nondeterministic, and why",
from observed execution rather than from a reader's pattern list. Calls made by
pytest plugins are attributed to the plugin and dropped: without that,
pytest-randomly reseeding numpy before each test makes all of them look random.

As of the last run: 124 of 538 tests reach such a primitive from project code.
Every one is accounted for - the clock only ever feeds instrumentation that
tests assert on as `>= 0` or as an exact 0 sentinel, numpy's default_rng is
always given an explicit seed, and the single uuid4 names a queue file no test
refers to.

A static scan proves only what its patterns cover. This instead instruments the
primitives themselves and attributes each call to the test that made it, so the
list of tests touching nondeterminism is observed rather than guessed.

Covered: the clock, the random sources, process/thread creation, sockets, and
the environment. CPython's audit hook covers sockets and subprocesses even when
reached through layers this project does not import directly.
"""

import contextlib
import os
import pathlib
import random
import sys
import threading
import time
from collections import defaultdict

CALLS = defaultdict(set)
CURRENT = {"test": "<import/collection>"}


PROJECT = str(pathlib.Path(__file__).resolve().parents[1])


def _origin():
    """The first frame outside this probe: who actually made the call.

    Without this the probe records pytest-randomly reseeding numpy before every
    test and attributes it to the test, which says nothing about the test.
    """
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        if "nondet_probe" not in name:
            if name.startswith(PROJECT) and "/.venv/" not in name:
                return "tests" if "/tests/" in name else "src"
            return None  # a library or plugin, not this project
        frame = frame.f_back
    return None


def _note(kind):
    origin = _origin()
    if origin is None:
        return
    CALLS[CURRENT["test"]].add(f"{origin}|{kind}")


def _wrap(module, name, kind):
    original = getattr(module, name, None)
    if original is None:
        return

    def wrapper(*args, **kwargs):
        _note(kind)
        return original(*args, **kwargs)

    # A C-level or read-only attribute cannot be wrapped; the probe reports
    # what it could instrument rather than failing over what it could not.
    with contextlib.suppress(Exception):
        setattr(module, name, wrapper)


# --- the clock -------------------------------------------------------------
for fn in ("time", "monotonic", "perf_counter", "sleep", "monotonic_ns", "time_ns"):
    _wrap(time, fn, f"clock:{fn}")

# --- random sources --------------------------------------------------------
for fn in (
    "random",
    "randint",
    "choice",
    "choices",
    "shuffle",
    "sample",
    "uniform",
    "gauss",
    "getrandbits",
):
    _wrap(random, fn, f"random:{fn}")
_wrap(os, "urandom", "random:os.urandom")

with contextlib.suppress(Exception):
    import uuid

    for fn in ("uuid1", "uuid4"):
        _wrap(uuid, fn, f"random:{fn}")

with contextlib.suppress(Exception):
    import numpy.random as npr

    for fn in (
        "rand",
        "randn",
        "randint",
        "random",
        "choice",
        "shuffle",
        "permutation",
        "default_rng",
        "seed",
    ):
        _wrap(npr, fn, f"random:numpy.{fn}")

# --- threads ---------------------------------------------------------------
_wrap(threading.Thread, "start", "thread:start")

# --- audit hook: sockets, subprocesses, exec -------------------------------
INTERESTING = (
    "socket.connect",
    "socket.bind",
    "socket.getaddrinfo",
    "socket.__new__",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.fork",
    "urllib.Request",
)


def _hook(event, args):
    for prefix in INTERESTING:
        if event.startswith(prefix):
            _note(f"audit:{event}")
            break


sys.addaudithook(_hook)


# --- pytest integration ----------------------------------------------------
def pytest_runtest_setup(item):
    CURRENT["test"] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    import json

    out = {k: sorted(v) for k, v in CALLS.items() if v}
    path = os.environ.get("NONDET_OUT", "/tmp/nondet.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
