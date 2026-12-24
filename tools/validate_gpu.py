"""Run reproducible GPU execution checks, retaining failures and rejected designs.

This is an execution gate, not a design-quality benchmark. Acceptance thresholds
are left at their public defaults. Every case runs on the explicitly chosen GPU,
sequentially, and owns a separate process group so a timeout reaps its workers.
"""

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from proteinhunters.doctor import model_capabilities
from proteinhunters.gradients import CYCLIC_RELPOS_FEATURE
from proteinhunters.model_catalog import MODELS

PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)


def cases(models, workflows, extended=False):
    """Return runnable cases and explicit exclusions from the requested matrix."""
    plan, excluded = [], []
    capabilities = model_capabilities()
    for model in models:
        for workflow in workflows:
            name = f"{model}-{workflow}"
            if not capabilities[model][workflow]:
                excluded.append(
                    {"case": name, "reason": "Not integrated; not counted as passing"}
                )
                continue
            plan.append(
                (name, model, workflow, ["--target-seq", PDL1, "--binder-length", "32"])
            )
    if extended:
        for model in sorted(set(models) & CYCLIC_RELPOS_FEATURE):
            plan.append(
                (
                    f"{model}-cyclic",
                    model,
                    "percent_x",
                    ["--target-seq", PDL1, "--binder-length", "20", "--cyclic"],
                )
            )
        if "boltz2" in models:
            for kind, sequence in (("dna", "ATGCATGCATGC"), ("rna", "AUGCAUGCAUGC")):
                plan.append(
                    (
                        f"boltz2-{kind}-target",
                        "boltz2",
                        "percent_x",
                        [
                            "--nucleic-seq",
                            sequence,
                            "--nucleic-type",
                            kind,
                            "--binder-length",
                            "32",
                        ],
                    )
                )
                plan.append(
                    (
                        f"boltz2-{kind}-binder",
                        "boltz2",
                        "percent_x",
                        [
                            "--target-seq",
                            PDL1,
                            "--binder-type",
                            kind,
                            "--binder-length",
                            "12",
                        ],
                    )
                )
            plan.extend(
                [
                    (
                        "boltz2-ligand",
                        "boltz2",
                        "percent_x",
                        ["--ligand-ccd", "SAM", "--binder-length", "32"],
                    ),
                    (
                        "boltz2-antibody",
                        "boltz2",
                        "percent_x",
                        [
                            "--target-seq",
                            PDL1,
                            "--binder-seq",
                            VHH,
                            "--binder-type",
                            "antibody",
                            "--cdr-positions",
                            "27-34,52-59,98-118",
                            "--no-framework-template",
                        ],
                    ),
                    (
                        "boltz2-multimer",
                        "boltz2",
                        "percent_x",
                        ["--target-seq", PDL1 + ":" + PDL1, "--binder-length", "32"],
                    ),
                ]
            )
    return plan, excluded


def execute(command, log_path, timeout):
    """Reap only this case's process group on interruption or timeout."""
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return process.wait(timeout=timeout)
        finally:
            # Native grandchildren may outlive a crashing Python parent. The
            # session belongs exclusively to this case, never to other GPU jobs.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            if process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def save_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def source_digest(root):
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def native_flags(model, native_directory=None, gradient_directory=None):
    """Select a candidate build explicitly, keeping installed defaults intact."""
    flags = []
    if native_directory is not None:
        directory = Path(native_directory).resolve()
        binary = "cf-ef2" if model in ("esmfold2", "esmfold2_fast") else "cf-af3"
        flags = [
            "--binary",
            str(directory / binary),
            "--mpnn-native",
            str(directory / "cf-mpnn"),
            "--featurizer",
            str(directory / "cpp/featurise/af3-featurise"),
        ]
    if gradient_directory is not None:
        worker = (
            "ef2_design_server"
            if model in ("esmfold2", "esmfold2_fast")
            else "design_server"
        )
        flags.extend(
            [
                "--gradient-binary",
                str(Path(gradient_directory).resolve() / worker),
            ]
        )
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu",
        type=int,
        required=True,
        help="Physical GPU index; no automatic GPU selection",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory; existing runs are never overwritten",
    )
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--native-directory", type=Path)
    parser.add_argument("--gradient-directory", type=Path)
    parser.add_argument("--workflows", default="percent_x,gumbel,hallucination")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Also check cyclic and Boltz2 antibody, ligand, nucleic and multimer routes",
    )
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per case")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the case matrix and start no processes",
    )
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.models.split(",")))
    workflows = list(dict.fromkeys(args.workflows.split(",")))
    if set(models) - MODELS.keys() or set(workflows) - {
        "cycling",
        "percent_x",
        "gumbel",
        "hallucination",
    }:
        parser.error("Unknown model or workflow")
    if args.gpu < 0 or args.timeout < 1:
        parser.error("GPU must be nonnegative and timeout must be positive")
    plan, excluded = cases(models, workflows, args.extended)
    if args.dry_run:
        print(
            json.dumps(
                {"cases": [row[0] for row in plan], "excluded": excluded}, indent=2
            )
        )
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    report = {
        "schema_version": 1,
        "scope": "GPU execution only; not scientific equivalence or experimental binding",
        "python": sys.version,
        "gpu": args.gpu,
        "source_sha256": source_digest(root),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "cases": [],
        "excluded": excluded,
        "all_complete": False,
    }
    save_report(output / "report.json", report)
    for name, model, workflow, target_flags in plan:
        command = [
            sys.executable,
            "-m",
            "proteinhunters.workflows.generate",
            "--model",
            model,
            "--workflow",
            workflow,
            "--gpu",
            str(args.gpu),
            "--designs",
            "1",
            "--cycles",
            "2",
            "--mpnn-samples",
            "2",
            "--seed",
            "7",
            "--hallucination-steps",
            "2",
            "--msa-mode",
            "single",
            "--output",
            str(output / name),
            *native_flags(model, args.native_directory, args.gradient_directory),
            *target_flags,
        ]
        result = {
            "case": name,
            "command": command,
            "complete": False,
            "source_sha256": source_digest(root),
        }
        started = time.perf_counter()
        try:
            result["returncode"] = execute(
                command, output / (name + ".log"), args.timeout
            )
            summary = json.loads((output / name / "summary.json").read_text())
            performance = json.loads(
                (output / name / "campaign/performance.json").read_text()
            )
            result["accepted"] = summary["accepted"]
            result["complete"] = (
                result["returncode"] == 0
                and summary["all_complete"] is True
                and summary["attempted_initializations"] == 1
                and len(performance["cycles_detail"]) == 2
                and all(
                    len(cycle["candidates"]) == 2
                    for cycle in performance["cycles_detail"]
                )
            )
            if (output / name / "export_failure.json").exists():
                result.update(complete=False, error="Accepted-design export failed")
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            result["error"] = f"{type(error).__name__}: {error}"
        result["seconds"] = time.perf_counter() - started
        report["cases"].append(result)
        save_report(output / "report.json", report)
        print(
            f"{'PASS' if result['complete'] else 'FAIL'} {name}: {result['seconds']:.1f}s",
            flush=True,
        )
    report["source_unchanged"] = source_digest(root) == report["source_sha256"] and all(
        row["source_sha256"] == report["source_sha256"] for row in report["cases"]
    )
    report["all_complete"] = (
        report["source_unchanged"]
        and len(report["cases"]) == len(plan)
        and all(row["complete"] for row in report["cases"])
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
