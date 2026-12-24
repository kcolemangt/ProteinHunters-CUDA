"""Standing guards against the ways a test here can stop being deterministic.

A suite is not made reliable by passing today; it is made reliable by the ways
it can go wrong being closed. Each guard below corresponds to a defect that was
actually found in this suite, and fails on the shape of the defect rather than
on a symptom, so a reintroduction is caught when it is written.

What is deliberately NOT asserted: that the suite is free of flakes. That is not
a property a test can check. These close the mechanisms; repeated runs under
load, shuffling and parallelism are what sample for what is left.
"""

import ast
import pathlib

import pytest
from budgets import PATIENT

TESTS = sorted(pathlib.Path(__file__).resolve().parent.glob("*.py"))

# A short timeout is legitimate only where the timeout IS what the test asserts.
# Both live in the stalled-response pair, and both are reached only after the
# worker is already up, so neither races interpreter startup.
# Keyed by the test that owns the short timeout, not by line number: a line
# number is invalidated by any edit above it, which makes the guard fail for
# reasons that have nothing to do with the defect it exists to catch.
TIMEOUT_EXCEPTIONS = {
    "test_native_startup_timeout_closes_the_worker": "the 0.1s budget IS what this asserts: start() must refuse rather than "
    "block on the worker's sleep",
    "test_native_stalled_response_times_out": "the response deadline under test, tightened only after the worker is "
    "up so it never races interpreter startup",
}


def _modules():
    for path in TESTS:
        if path.name == pathlib.Path(__file__).name:
            continue
        yield path, ast.parse(path.read_text())


def _owner(tree, lineno):
    """The test function containing this line, or None at module level."""
    best = None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.lineno <= lineno <= (node.end_lineno or node.lineno)
            and (best is None or node.lineno > best.lineno)
        ):
            best = node
    return best.name if best else None


def test_no_test_asserts_success_inside_a_short_timeout():
    """The flake that started this: a 0.1s budget covering interpreter startup.

    27ms idle, 0.113-0.300s under load, so the test failed on a busy machine and
    nowhere else. Any new numeric timeout must be PATIENT unless the timeout is
    the thing being asserted, and then it must be listed above with a reason.
    """
    offenders = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "timeout"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, (int, float))
                        and kw.value.value < PATIENT
                        and _owner(tree, kw.value.lineno) not in TIMEOUT_EXCEPTIONS
                    ):
                        offenders.append(
                            f"{path.name}:{kw.value.lineno} timeout={kw.value.value}"
                        )
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "timeout"
                        and isinstance(node.value.value, (int, float))
                        and node.value.value < PATIENT
                        and _owner(tree, node.lineno) not in TIMEOUT_EXCEPTIONS
                    ):
                        offenders.append(
                            f"{path.name}:{node.lineno} .timeout = {node.value.value}"
                        )
    assert not offenders, (
        "short timeouts on paths that assert success; use budgets.PATIENT, or "
        "add to TIMEOUT_EXCEPTIONS if the timeout is the assertion: " + str(offenders)
    )


@pytest.mark.parametrize("target", ["os.environ", "sys.modules", "sys.path"])
def test_process_wide_state_is_only_touched_through_monkeypatch(target):
    """Anything set directly here survives into whatever test runs next.

    monkeypatch undoes its changes at teardown; a bare assignment does not, and
    the result is a suite whose verdict depends on the order it ran in.
    """
    head, attr = target.split(".")

    def names_the_target(node):
        """True for `sys.path`, `sys.path[...]` and the like."""
        base = node.value if isinstance(node, ast.Subscript) else node
        return (
            isinstance(base, ast.Attribute)
            and base.attr == attr
            and isinstance(base.value, ast.Name)
            and base.value.id == head
        )

    # sys.path is mutated by method call, not assignment: an earlier version of
    # this guard only examined Assign and AugAssign, so sys.path.append('/x')
    # passed it. The parametrisation claimed a coverage the body did not have.
    mutators = {"append", "insert", "extend", "remove", "pop", "clear", "update"}
    offenders = []
    for path, tree in _modules():
        lines = path.read_text().splitlines()

        def report(node, path=path, lines=lines):
            offenders.append(
                f"{path.name}:{node.lineno} {lines[node.lineno - 1].strip()}"
            )

        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(names_the_target(t) for t in targets):
                    report(node)
            elif isinstance(node, ast.Delete):
                if any(names_the_target(t) for t in node.targets):
                    report(node)
            elif isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in mutators
                    and names_the_target(func.value)
                ):
                    report(node)
    assert not offenders, f"{target} mutated outside monkeypatch: {offenders}"


def test_no_test_reaches_the_network():
    """The suite runs with sockets disabled; keep it that way.

    test_weight_setup is the only suite that exercises a download, and it
    monkeypatches urlopen. A real call would make the result depend on a
    network this project does not need.
    """
    offenders = []
    for path, tree in _modules():
        src = path.read_text()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                for name in names:
                    if name.split(".")[0] in {"socket", "requests", "httpx", "urllib3"}:
                        offenders.append(f"{path.name}:{node.lineno} imports {name}")
        if "urlopen" in src and "monkeypatch" not in src:
            offenders.append(f"{path.name} calls urlopen without monkeypatch")
    assert not offenders, offenders


def test_the_patient_budget_is_long_enough_to_absorb_a_loaded_machine():
    """Measured: the suite runs ~10x slower under full CPU load.

    PATIENT must stay far above anything a worker legitimately takes, or this
    whole class of fix quietly stops working.
    """
    assert PATIENT >= 30


def test_numpy_testing_is_imported_before_any_test_can_patch_subprocess():
    """See tests/conftest.py: the lazy import runs subprocess on some versions.

    If this fails, the eager import has been removed and the order-dependent
    failure it closes is available again to any test that stubs subprocess.run.
    """
    import sys

    assert "numpy.testing" in sys.modules


def test_binary_formats_pin_their_byte_order():
    """Host byte order is the one input a test cannot vary on this machine.

    Every runner here, hosted or local, is little-endian, and big-endian
    emulation needs a privileged binfmt handler, so a `struct` format or numpy
    dtype that defers to the host would go unnoticed until someone ran this on
    s390x. Pinning every specifier makes the behaviour the same everywhere by
    construction rather than by testing.

    This walks every string literal in the source, because the first version of
    this guard matched only `dtype=` and `struct.*` call sites: it missed the
    else branch of `dtype="<i4" if kind == "i" else "<f4"` and missed
    `astype("<i4")` entirely, and an injected host-order dtype went undetected.
    """
    import ast
    import re

    # A width-bearing numeric dtype: i4, <f4, =u8. A bare "i" or "f" is a kind
    # flag elsewhere in this codebase, not a dtype, so width is required.
    dtype_like = re.compile(r"^(?P<order>[<>=|@!]?)[iuf][0-9]+$")
    struct_like = re.compile(r"^(?P<order>[<>=|@!]?)[0-9]*[BbHhIiLlQqfd]+$")

    source_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    offenders = []
    for path in sorted(source_root.rglob("*.py")):
        text = path.read_text()
        tree = ast.parse(text)
        struct_args = {
            id(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "struct"
            for arg in node.args[:1]
            if isinstance(arg, ast.Constant)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            value = node.value
            match = dtype_like.match(value)
            kind = "dtype"
            if match is None and id(node) in struct_args:
                match, kind = struct_like.match(value), "struct"
            if match is None:
                continue
            if match.group("order") not in ("<", ">", "!", "|"):
                offenders.append(f"{path.name}:{node.lineno} {kind} {value!r}")
    assert not offenders, (
        "binary formats must name their byte order (< > !), not inherit the "
        f"host's: {offenders}"
    )
