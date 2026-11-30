"""Share a queue of designer/AF3-assessor experiments across explicitly chosen GPUs.

Run one process per GPU with the same output directory. Per-model locks prevent
duplicate work; completed results are reused. A failed model remains visible and
does not stop other models. No GPU outside --gpu is selected by this process.
"""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

from proteinhunters.model_catalog import MODELS
from tools.validate_gpu import execute, save_report, source_digest


def complete(path):
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    return report.get("all_complete", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = args.models.split(",")
    if set(models) - MODELS.keys() or len(set(models)) != len(models) or args.gpu < 0:
        parser.error("Unknown/duplicate models or invalid GPU")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    worker = {
        "gpu": args.gpu,
        "models": [],
        "failures": [],
        "finished": False,
        "source_sha256": source_digest(root),
    }
    worker_path = base / f"worker-gpu{args.gpu}.json"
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
                if previous.get("all_complete") or previous.get("stage") == "failed":
                    continue
            status = {
                "model": model,
                "gpu": args.gpu,
                "stage": "design",
                "all_complete": False,
                "started_unix": time.time(),
            }
            save_report(status_path, status)
            worker["models"].append(model)
            save_report(worker_path, worker)
            try:
                for stage, module, extra in (
                    ("design", "tools.benchmark_framework_design", ["--model", model]),
                    (
                        "assessment",
                        "tools.assess_framework_design",
                        [
                            "--model",
                            "alphafold3",
                            "--skip-parent-controls",
                            "--runs",
                            str(directory / "design"),
                        ],
                    ),
                ):
                    report_path = directory / stage / "report.json"
                    if complete(report_path):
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
                    if code or not complete(report_path):
                        raise RuntimeError(
                            f"{stage} failed: exit {code}; see {directory / (stage + '.log')}"
                        )
                status.update(stage="complete", all_complete=True)
                print(f"DONE GPU {args.gpu} {model}", flush=True)
            except Exception as error:
                status.update(stage="failed", error=f"{type(error).__name__}: {error}")
                worker["failures"].append(model)
                print(f"FAIL GPU {args.gpu} {model}: {error}", flush=True)
            status["finished_unix"] = time.time()
            save_report(status_path, status)
            save_report(worker_path, worker)
    worker["finished"] = True
    worker["source_unchanged"] = worker["source_sha256"] == source_digest(root)
    save_report(worker_path, worker)
    if worker["failures"] or not worker["source_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
