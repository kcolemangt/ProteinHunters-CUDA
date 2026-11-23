"""Does tools/perturb.py perturb what it says it perturbs?

A perturbation harness that silently fails to take effect turns every clean
run under it into false reassurance, and nothing else would notice. Each check
here passes under its own PERTURB mode and fails without the plugin loaded,
which is what makes it evidence rather than decoration; it skips in an ordinary
run, so it costs nothing until the determinism or musl jobs exercise the modes.

The rng check is the reason this file exists in this shape. Comparing two
random() values across tests proves nothing, because the generator advances
either way: the first version did exactly that and would have passed with the
plugin disabled. Pinning a seed in one test and checking that the next does not
continue from it is what distinguishes rescrambled from merely advanced.
"""

import os
import random
import sys
import uuid

MODE = os.environ.get("PERTURB", "")
FACTOR = float(os.environ.get("CLOCK_FACTOR", "50"))


def test_clock_is_actually_inflated():
    if MODE != "clock":
        import pytest

        pytest.skip("not the clock mode")
    # measure a real interval with a clock the plugin did NOT wrap
    import time as t  # read through the module, as the product does

    a = t.monotonic()
    b = t.perf_counter()
    target = 0.05
    start = os.times()[4]
    while os.times()[4] - start < target:
        pass
    da, db = t.monotonic() - a, t.perf_counter() - b
    # reported elapsed should be ~FACTOR times the ~0.05s actually spent
    assert da > target * FACTOR * 0.5, f"monotonic only advanced {da:.3f}s"
    assert db > target * FACTOR * 0.5, f"perf_counter only advanced {db:.3f}s"
    print(f"\n  real ~{target}s -> monotonic {da:.2f}s, perf_counter {db:.2f}s")


def test_uuid_is_actually_a_counter():
    if MODE != "uuid":
        import pytest

        pytest.skip("not the uuid mode")
    a, b = uuid.uuid4().hex, uuid.uuid4().hex
    assert int(a, 16) + 1 == int(b, 16), f"{a} then {b} is not a counter"


def test_switch_interval_is_actually_minimal():
    if MODE != "threads":
        import pytest

        pytest.skip("not the threads mode")
    assert sys.getswitchinterval() <= 1e-5, sys.getswitchinterval()


KNOWN_SEED = 12345


def test_rng_state_is_rescrambled_a():
    """Leave the generator on a known seed for the next test to notice."""
    if MODE != "rng":
        import pytest

        pytest.skip("not the rng mode")
    random.seed(KNOWN_SEED)


def test_rng_state_is_rescrambled_b():
    """If setup did not reseed, this is exactly the value after KNOWN_SEED.

    Comparing two random() calls across tests proves nothing: the generator
    advances either way. Pinning a seed in the previous test and checking the
    continuation is what distinguishes rescrambled from merely advanced.
    """
    if MODE != "rng":
        import pytest

        pytest.skip("not the rng mode")
    expected = random.Random(KNOWN_SEED).random()
    assert random.random() != expected, "global RNG was not rescrambled at setup"
