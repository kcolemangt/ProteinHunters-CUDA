"""Check installation prerequisites without loading models or starting CUDA."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

from proteinhunters.gradients import (
    CYCLIC_BOND_FEATURE,
    CYCLIC_MODELS,
    CYCLIC_RELPOS_FEATURE,
    EF2_FEATURE,
    GRADIENT_MODELS,
    cyclic_mechanism,
)
from proteinhunters.layout import root as checkout_root
from proteinhunters.model_catalog import (
    MODELS,
    SOFT_MODELS,
    local_checkpoint,
    local_dependencies,
)
from proteinhunters.mpnn_native import MpnnNativeSession
from proteinhunters.redesign import CHECKPOINTS

WORKFLOWS = ("predict", "cycling", "gumbel", "hallucination")
WORKFLOW_ALIASES = {"percent_x": "cycling"}


def _normalize_workflow(value):
    return WORKFLOW_ALIASES.get(value, value)


def model_capabilities():
    """Report the same gates the workflow uses, without implying scientific parity."""
    return {
        model: {
            "predict": True,
            "cycling": True,
            "percent_x": True,
            "gumbel": model in SOFT_MODELS,
            "hallucination": model in GRADIENT_MODELS,
            "cyclic": model in CYCLIC_MODELS,
            "cyclic_relpos": model in CYCLIC_RELPOS_FEATURE,
            "cyclic_bond": model in CYCLIC_BOND_FEATURE,
            "cyclic_mechanism": cyclic_mechanism(model),
        }
        for model in MODELS
    }


def inspect_installation(
    root,
    *,
    model="boltz2",
    workflow="cycling",
    mpnn_model="soluble_mpnn",
    weights_root=None,
    antibody_auto=False,
    cyclic=False,
    gpu=None,
):
    """Return actionable checks; never fetch files, compile code or start workers.

    A passing report establishes local prerequisites, not GPU execution, design
    quality or support for arbitrary conditioning on an input job.
    """
    workflow = _normalize_workflow(workflow)
    if (
        model not in MODELS
        or workflow not in WORKFLOWS
        or mpnn_model not in CHECKPOINTS
    ):
        raise ValueError("Unknown model, workflow or MPNN model")
    base = Path(root).resolve()
    native = base / "native" / "colabfold-cuda"
    weights = Path(weights_root or base / "weights")
    checks = []

    def record(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    def file_check(name, path, *, executable=False):
        ok = path.is_file() and path.stat().st_size > 0
        if executable:
            ok = ok and os.access(path, os.X_OK)
        record(
            name,
            ok,
            path if ok else f"Missing {'executable' if executable else 'file'}: {path}",
        )
        return ok

    supported = model_capabilities()[model][workflow]
    record(
        "workflow",
        supported,
        f"{model}: {workflow}"
        if supported
        else f"{workflow} is not integrated for {model}",
    )
    if cyclic:
        mech = cyclic_mechanism(model)
        record(
            "cyclic_relpos",
            model in CYCLIC_MODELS,
            f"--cyclic supported for {model} ({mech})"
            if mech
            else f"--cyclic unavailable for {model}",
        )
    file_check(
        "predictor",
        native / ("cf-ef2" if model in EF2_FEATURE else "cf-af3"),
        executable=True,
    )
    try:
        local_checkpoint(weights, model)
        local_dependencies(weights, model)
    except (OSError, ValueError) as error:
        record("structure_weights", False, error)
    else:
        record("structure_weights", True, weights)

    if workflow == "hallucination":
        file_check(
            "featurizer", native / "cpp/featurise/af3-featurise", executable=True
        )
        program = "ef2_design_server" if model in EF2_FEATURE else "design_server"
        file_check("gradient_worker", base / "build/grad" / program, executable=True)

    if workflow != "predict":
        _, checkpoint = CHECKPOINTS[mpnn_model]
        converted = native / "mpnn/weights"
        blob = MpnnNativeSession.blob_name(checkpoint)
        native_ready = (
            (native / "cf-mpnn").is_file()
            and os.access(native / "cf-mpnn", os.X_OK)
            and all(
                (converted / name).is_file() and (converted / name).stat().st_size > 0
                for name in (blob, MpnnNativeSession.STARTUP_BLOB, "periodic_table.bin")
            )
        )
        if native_ready:
            record("mpnn", True, f"Native {mpnn_model}: {converted / blob}")
        else:
            python = Path(os.environ.get("MPNN_PYTHON", base / ".venv-mpnn/bin/python"))
            entrypoint = Path(
                os.environ.get(
                    "PROTEINHUNTERS_MPNN_ENTRYPOINT", base / "native/LigandMPNN/run.py"
                )
            )
            file_check("mpnn_python", python, executable=True)
            file_check("mpnn_entrypoint", entrypoint)
            file_check(
                "mpnn_checkpoint", entrypoint.parent / "model_params" / checkpoint
            )

    if antibody_auto:
        record(
            "anarci",
            importlib.util.find_spec("anarci") is not None,
            "Install the antibody extra: uv pip install '.[antibody]'",
        )
        hmmscan = shutil.which("hmmscan")
        record(
            "hmmscan",
            hmmscan is not None,
            hmmscan
            or "Install HMMER and put hmmscan on PATH; explicit --cdr-positions needs neither tool",
        )

    if gpu is not None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={gpu}",
                    "--query-gpu=name,memory.free,compute_cap",
                    "--format=csv,noheader",
                ],
                text=True,
                capture_output=True,
                check=False,
                timeout=15,
            )
            record(
                "gpu",
                result.returncode == 0,
                result.stdout.strip() or result.stderr.strip(),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            record("gpu", False, error)
    return {
        "schema_version": 1,
        "root": str(base),
        "model": model,
        "workflow": workflow,
        "ready": all(check["ok"] for check in checks),
        "scope": "Local prerequisites only; no model execution or scientific validation",
        "checks": checks,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=checkout_root(),
        help="Source checkout; required for installations outside a checkout",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default="boltz2",
        help="Structure model to check prerequisites for (default: boltz2)",
    )
    parser.add_argument(
        "--workflow",
        type=_normalize_workflow,
        choices=WORKFLOWS,
        default="cycling",
        help="Workflow to check prerequisites for (default: cycling; alias: percent_x)",
    )
    parser.add_argument(
        "--mpnn-model",
        choices=sorted(CHECKPOINTS),
        default="soluble_mpnn",
        help="MPNN checkpoint to verify for redesign workflows (default: soluble_mpnn)",
    )
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=os.environ.get("PROTEINHUNTERS_CUDA_WEIGHTS_ROOT"),
        help="Directory containing downloaded structure model weights",
    )
    parser.add_argument(
        "--antibody-auto",
        action="store_true",
        help="Also check optional ANARCI and HMMER hmmscan tools for automatic CDR numbering",
    )
    parser.add_argument(
        "--cyclic",
        action="store_true",
        help="Also verify wrapped cyclic positional encoding support for --model",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        help="Also query this physical GPU through nvidia-smi; does not allocate GPU memory",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="Show integrated workflows and exit"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print a machine-readable report"
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_models:
        print(json.dumps(model_capabilities(), indent=2))
        return
    if args.root is None:
        parser.error("Pass --root pointing to the source checkout")
    if args.gpu is not None and args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    report = inspect_installation(
        args.root,
        model=args.model,
        workflow=args.workflow,
        mpnn_model=args.mpnn_model,
        weights_root=args.weights_root,
        antibody_auto=args.antibody_auto,
        cyclic=args.cyclic,
        gpu=args.gpu,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for check in report["checks"]:
            print(
                f"{'OK' if check['ok'] else 'MISSING'} {check['name']}: {check['detail']}"
            )
        print(report["scope"])
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
