"""Attack exactly the nondeterministic inputs a test is exposed to.

Classifying a test as "touches the clock" says it could vary. Showing that its
verdict is unchanged while the clock is driven adversarially says it does not.

PERTURB selects the attack:

  clock   every measured interval is reported CLOCK_FACTOR times longer than it
          really was, monotonicity preserved. A test that asserts success inside
          a timeout fails here if its budget has less than CLOCK_FACTOR headroom,
          which is precisely the defect this suite had.
  rng     the global random and numpy seeds are scrambled before each test, so a
          test that leans on global RNG state rather than its own seed diverges.
  uuid    uuid4 becomes a counter, so a test that depends on name randomness or
          on names being unpredictable diverges.
  threads the interpreter switch interval is driven to its minimum, forcing
          aggressive interleaving at every bytecode boundary.
"""

import contextlib
import os
import random
import sys
import time
import uuid

MODE = os.environ.get("PERTURB", "")
FACTOR = float(os.environ.get("CLOCK_FACTOR", "50"))

if MODE == "clock":
    _origin_m, _origin_p, _origin_t = (
        time.monotonic(),
        time.perf_counter(),
        time.time(),
    )
    _real_m, _real_p, _real_t = time.monotonic, time.perf_counter, time.time

    def monotonic():
        return _origin_m + (_real_m() - _origin_m) * FACTOR

    def perf_counter():
        return _origin_p + (_real_p() - _origin_p) * FACTOR

    def _time():
        return _origin_t + (_real_t() - _origin_t) * FACTOR

    time.monotonic, time.perf_counter, time.time = monotonic, perf_counter, _time

if MODE == "uuid":
    _n = iter(range(1, 10**9))

    class _Fixed:
        def __init__(self, i):
            self.hex = f"{i:032x}"

        def __str__(self):
            return self.hex

    uuid.uuid4 = lambda: _Fixed(next(_n))

if MODE == "threads":
    sys.setswitchinterval(1e-6)


def pytest_runtest_setup(item):
    if MODE == "rng":
        # a different global state for every test; anything that depends on it
        # rather than on its own seed cannot survive this
        random.seed(random.randrange(10**9))
        # numpy is optional for the harness; without it the python-level
        # scramble still runs rather than the whole perturbation failing.
        with contextlib.suppress(Exception):
            import numpy as np

            np.random.seed(random.randrange(2**31 - 1))
