"""Where a checkout of this project keeps the pieces a run needs.

Every path a run needs - the fold binary, the weights, the MPNN environment,
the featuriser, the gradient worker - already had a flag and an environment
variable, and nothing ever filled them in, so the shortest working command
named six paths that are the same in every checkout. This module supplies
them as a last resort.

The order is explicit flag, then environment variable, then the convention
here. Nothing that already works changes: a flag still wins, and so does an
environment variable.

A convention is not a promise. These paths are filled in whether or not the
file exists, so a missing binary or an empty weights directory fails exactly
where it failed before, naming the path it looked for. `weights/` in
particular is supplied by the user and is often the one that is missing.

Outside a checkout - an installed wheel, with no `native/` beside it - there
is nothing to point at and `defaults()` returns nothing, leaving the flag and
the environment variable as the only ways to say where things are.
"""

import os
from pathlib import Path

from proteinhunters.gradients import EF2_FEATURE

_ROOT = Path(__file__).resolve().parents[2]

#: Files that mark the repository root rather than some directory above it.
_MARKERS = ("upstream.json", "native")


def root():
    """The checkout this package was imported from, or None if it is not one."""
    base = Path(os.environ.get("PROTEINHUNTERS_ROOT", _ROOT)).expanduser().resolve()
    if all((base / marker).exists() for marker in _MARKERS):
        return base
    return None


def unresolved_message(missing):
    """Why the conventional paths could not be filled in, and what to do.

    Three situations reach the same "you must name these paths" error and need
    different answers, and saying only which flags are unset sends a reader
    looking for the wrong thing. The common case by far is a fresh checkout
    whose native source was never fetched, where naming the flags is exactly
    the wrong advice: there is no binary at any path yet.
    """
    named = ", ".join("--" + name.replace("_", "-") for name in sorted(missing))
    if root() is not None:
        # In a checkout with native/ present, so the paths were filled in and
        # something else emptied them - an explicit empty flag, most likely.
        return f"No path for {named}; pass them explicitly."
    if (_ROOT / "upstream.json").exists():
        return (
            f"No path for {named}.\n"
            "This is a checkout of the project, but native/ is not in it, so "
            "there is no fold binary to point at yet and naming the flags will "
            "not help. Fetch the native source first:\n"
            "    sh tools/setup.sh --skip-build\n"
            "Official source archives include the pinned native source; setup "
            "restores it offline. Then build it and supply model weights."
        )
    return (
        f"No path for {named}.\n"
        "The package is installed outside a checkout, so there is no native/ "
        "beside it to resolve against. Pass each path explicitly, or set its "
        "environment variable; `--help` lists both."
    )


def defaults(model=None):
    """Conventional paths for this checkout, keyed by argparse destination.

    `model` selects the fold binary: `esmfold2` and `esmfold2_fast` are served
    by `cf-ef2` and every other model by `cf-af3`. The binary rejects a model
    it does not serve rather than folding with it, so choosing here turns a
    run that would have failed into one that works.
    """
    base = root()
    if base is None:
        return {}
    native = base / "native" / "colabfold-cuda"
    ef2 = model in EF2_FEATURE
    binary = "cf-ef2" if ef2 else "cf-af3"
    gradient = "ef2_design_server" if ef2 else "design_server"
    return {
        "binary": native / binary,
        "weights_root": base / "weights",
        "mpnn_python": base / ".venv-mpnn" / "bin" / "python",
        "mpnn_entrypoint": base / "native" / "LigandMPNN" / "run.py",
        "featurizer": native / "cpp" / "featurise" / "af3-featurise",
        "gradient_binary": base / "build" / "grad" / gradient,
        "msa_search_binary": native / "cpp/featurise/msa-search",
    }


def apply_defaults(args, model=None):
    """Fill in whatever `args` left unset, and report what was filled.

    Only an attribute the parser already defines is touched, so a parser
    without `--gradient-binary` does not grow one.
    """
    filled = {}
    for name, value in defaults(
        model if model is not None else getattr(args, "model", None)
    ).items():
        if hasattr(args, name) and not getattr(args, name):
            setattr(args, name, str(value))
            filled[name] = str(value)
    return filled
