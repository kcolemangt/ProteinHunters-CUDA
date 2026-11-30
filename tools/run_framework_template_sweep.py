"""Share matched template/no-template design campaigns across selected GPUs."""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.model_catalog import MODELS
from tools.run_framework_msa_sweep import complete
from tools.validate_gpu import execute, save_report, source_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument(
        "--models",
        default="intellifold2,chai1,mol1,rosettafold3,opendde,protenix2,boltz2,openbind0,alphafold3,esmfold2,esmfold2_fast",
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = args.models.split(",")
    if set(models) - MODELS.keys() or len(models) != len(set(models)) or args.gpu < 0:
        parser.error("Unknown/duplicate models or invalid GPU")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    state = {
        "gpu": args.gpu,
        "source_sha256": source_digest(root),
        "models": [],
        "failures": [],
        "finished": False,
    }
    state_path = base / f"worker-gpu{args.gpu}.json"
    for model in models:
        directory = base / model
        directory.mkdir(exist_ok=True)
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            status_path = directory / "status.json"
            if status_path.exists():
                previous = json.loads(status_path.read_text())
                if previous.get("all_complete") or previous.get("stage") in {
                    "failed",
                    "unsupported",
                }:
                    continue
            if model not in FRAMEWORK_TEMPLATE_MODELS:
                save_report(
                    status_path,
                    {
                        "model": model,
                        "stage": "unsupported",
                        "reason": "Native ESMFold2 trunk does not consume structural templates",
                    },
                )
                continue
            status = {
                "model": model,
                "gpu": args.gpu,
                "stage": "design",
                "all_complete": False,
                "started_unix": time.time(),
            }
            state["models"].append(model)
            save_report(state_path, state)
            save_report(status_path, status)
            try:
                for stage, module, extra in (
                    (
                        "design",
                        "tools.benchmark_framework_design",
                        ["--model", model, "--conditioning", "template"],
                    ),
                    (
                        "assessment-msa",
                        "tools.assess_framework_design",
                        [
                            "--model",
                            "alphafold3",
                            "--condition",
                            "msa",
                            "--retain-pae",
                            "--skip-parent-controls",
                            "--runs",
                            str(directory / "design"),
                        ],
                    ),
                    (
                        "assessment-template",
                        "tools.assess_framework_design",
                        [
                            "--model",
                            "alphafold3",
                            "--condition",
                            "template",
                            "--retain-pae",
                            "--skip-parent-controls",
                            "--runs",
                            str(directory / "design"),
                        ],
                    ),
                ):
                    report = directory / stage / "report.json"
                    if complete(report):
                        continue
                    status["stage"] = stage
                    save_report(status_path, status)
                    command = [
                        sys.executable,
                        "-m",
                        module,
                        "--fixtures",
                        str(args.fixtures.resolve()),
                        "--gpu",
                        str(args.gpu),
                        "--output",
                        str(directory / stage),
                        *extra,
                    ]
                    print(f"START GPU {args.gpu} {model} {stage}", flush=True)
                    code = execute(command, directory / (stage + ".log"), 21600)
                    if code or not complete(report):
                        raise RuntimeError(
                            f"{stage} failed: exit {code}; see {directory / (stage + '.log')}"
                        )
                status.update(stage="complete", all_complete=True)
                print(f"DONE GPU {args.gpu} {model}", flush=True)
            except Exception as error:
                status.update(stage="failed", error=f"{type(error).__name__}: {error}")
                state["failures"].append(model)
                print(f"FAIL GPU {args.gpu} {model}: {error}", flush=True)
            status["finished_unix"] = time.time()
            save_report(status_path, status)
            save_report(state_path, state)
    state["finished"] = True
    state["source_unchanged"] = state["source_sha256"] == source_digest(root)
    save_report(state_path, state)
    if state["failures"] or not state["source_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
