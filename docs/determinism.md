# Keeping the test suite deterministic

A test that fails once in fifty runs is worse than one that fails always: it
teaches people to re-run rather than to look. This describes what is in place to
stop that, and how to run each check yourself.

Everything here runs in CI on every push - see the `determinism` and `isolation`
jobs in `.github/workflows/tests.yml` - so none of it needs to be remembered.

## The rule the budgets follow

A test that asserts a worker **succeeds** must not also assert that it was
quick. Interpreter startup is about 30 ms on an idle machine here and 0.3 s
under full load, so a budget chosen to look tidy becomes a failure that depends
on what else the machine is doing. That is not hypothetical: a `timeout=0.1`
covering interpreter startup failed 20 times out of 20 under load.

Use `budgets.PATIENT`. Only a test whose assertion **is** the timeout should use
a short one, and it should keep the short clock on the step under test rather
than on process startup - start the worker patiently, then tighten.
`tests/test_flake_guards.py` enforces this and lists the two legitimate
exceptions by name.

## Running the checks

Install the extra first: `pip install '.[test,flake]'`.

```sh
# Order: pytest-randomly reshuffles and reseeds per test on every run.
pytest -q                      # a different order each time
pytest -q --randomly-seed=2    # or a specific one, to reproduce a failure
pytest -q -n auto              # parallel: shared state, tmp collisions

# Hash seed: dict and set iteration order.
PYTHONHASHSEED=0 pytest -q

# Isolation: every test alone in a fresh interpreter. Exhaustive over
# cross-test dependence rather than a sample of orderings.
pytest -q --collect-only | grep '::' > ids.txt
xargs -P 4 -I{} sh -c 'pytest "{}" -q >/dev/null || echo "{}"' < ids.txt
```

## Perturbation: attack the inputs, do not just classify them

`tools/perturb.py` corrupts one source of nondeterminism at a time. A test whose
verdict is unchanged while its only nondeterministic input is driven
adversarially does not depend on it.

```sh
PYTHONPATH=tools PERTURB=clock CLOCK_FACTOR=50 pytest -q -p perturb
PYTHONPATH=tools PERTURB=rng     pytest -q -p perturb
PYTHONPATH=tools PERTURB=uuid    pytest -q -p perturb
PYTHONPATH=tools PERTURB=threads pytest -q -p perturb
```

`clock` reports every interval inflated by `CLOCK_FACTOR`, which is a machine
that much slower. The suite passes at 200x. For scale, the worst real condition
measured here - every core saturated - was 10x, so the budgets carry about
twenty times the margin the worst observed case needs. Past roughly 400x what
breaks is a deadline shrinking in real terms, which is inherent to deadlines
rather than a defect.

## Which tests could vary, and why

```sh
PYTHONPATH=tools NONDET_OUT=nondet.json pytest -q -p no:randomly -p nondet_probe
```

`tools/nondet_probe.py` wraps the clock, the random sources, thread and process
creation, and installs an audit hook for sockets and subprocesses, then
attributes every call to the test that made it. Attribution is the point:
without it the report says every test touches randomness, because
pytest-randomly reseeds numpy before each test, which says nothing about the
test.

The last run put 124 of 539 tests in contact with such a primitive, all
accounted for: the clock only feeds instrumentation that tests assert on as
`>= 0` or as an exact `0` sentinel, `numpy.random.default_rng` is given an
explicit seed at both call sites, and the one `uuid4` names a queue file no
test refers to.

## What this does and does not establish

It closes mechanisms. It does not prove that no flaky test remains - that is a
claim about future runs on unknown hardware, and no amount of passing runs
settles it. Six order- or timing-dependent failures have been found and fixed
this way, the most recent of which appeared only on Python 3.9 under two of
twelve shuffle seeds, so the checks are worth running rather than trusted to
have finished the job.

If you find a flake, reproduce it with `--randomly-seed=<seed>` from the failing
run, fix the mechanism rather than the symptom, and add a guard to
`tests/test_flake_guards.py` that fails on its shape.

## Platforms this package cannot run on

Two axes come up when asking where else the suite should be checked, and
neither is a gap in the checking: they are platforms the package cannot be
installed on at all, so determinism there is not a question it has.

- **32-bit Linux.** Neither numpy nor gemmi publishes an `i686` wheel for any
  version in the supported ranges (`numpy>=1.26`, `gemmi>=0.7`), so both would
  have to be built from source. Confirmed against PyPI release metadata.
- **Big-endian (s390x and similar).** Same answer, and for the same reason: no
  `s390x` wheel exists for either dependency in range. Running it would also
  need a qemu `binfmt_misc` handler registered on the host, which is a
  privileged, machine-wide change.

Byte order is handled by construction instead. Every `struct` format and numpy
dtype in `src/` names its byte order explicitly, so the same bytes parse the
same way regardless of the host, and
`test_binary_formats_pin_their_byte_order` fails on any that stops doing so.

The suite also assumes POSIX: several tests write stub workers with a `#!` line
and `chmod(0o755)` them, and the package drives Linux CUDA binaries. Windows is
not a target, so it is not a missing row either.

## Attack the guards, not just the code

Three of the guards in `tests/test_flake_guards.py` were broken when first
written, and each was found by injecting the defect it claimed to catch rather
than by reading it:

- the short-timeout guard allowlisted its two legitimate cases **by line
  number**, so editing anything above them broke it;
- the byte-order guard matched only `dtype=` and `struct.*` call sites, so it
  missed `astype("i4")` and the else branch of a conditional dtype;
- the process-state guard parametrised over `sys.path` but examined only
  assignments, so `sys.path.append('/x')` passed it.

A guard that has not been attacked is not known to work. When adding one, plant
the thing it is supposed to catch, watch it fail, then restore - and prefer a
rule that matches on grammar over one that matches on position.

The probe was checked the same way, by planting tests that touch the clock,
unseeded `random` and `uuid4`, plus a control that touches nothing. It reported
the first three against the right test and left the control out, so it both
detects and does not invent. That is the whole apparatus checked: the guards,
the fixes, the perturbation modes and the probe.

## A de-flaked test must still fail for its own reason

Widening a timeout or a float tolerance to stop a test flaking can also stop it
testing anything. The check is to break the product the test covers and confirm
the test still fails. Every fix listed above was put through this:

| fix | product defect injected | result |
|---|---|---|
| stalled-response split | response timeout removed | hangs, which is not a pass |
| startup-timeout bound | `start()` made to block for an hour | fails |
| layout fixture | resolver returns nothing | 4 fail |
| ef2 server deadline | leaked job path; dropped `--passes`; no atomic rename | fails on each |
| float tolerance | rng seed shifted by one | 11 fail |
| git skip | tree verification weakened | fails rather than skips |
| completion test | worker reply discarded | fails |

Two notes on method. Aim the injection at what the test actually claims: the
first attempt here renamed `--job=` in the product and called the ef2 test
vacuous, when that test asserts the flag is *absent* from the request, so the
rename never violated it. And restore in a `finally` - an earlier harness here
raised on a hang before restoring and left product code mutated, which
`git status` caught straight away but which would have been committed by a less
careful next step.
