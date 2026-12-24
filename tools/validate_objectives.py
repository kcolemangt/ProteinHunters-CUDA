"""Exercise portable motif/contact/pocket and multi-antigen design on native GPUs.

Uses the caller's real motif and two-target fixture. Public quality thresholds
remain enabled; zero accepted designs is a valid execution result, never evidence
of experimental binding. Each candidate must retain fixed motif identities and
assess every required target context. Shared MSA searches are real and cached.
Run from the checkout: python -m tools.validate_objectives --help.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from proteinhunters.constraints import Contact, Motif, Pocket, Requirements
from proteinhunters.job_spec import build
from proteinhunters.layout import defaults
from proteinhunters.model_catalog import MODELS
from proteinhunters.msa import DEFAULT_CACHE
from tools.validate_gpu import PDL1, execute, save_report, source_digest

ROOT = Path(__file__).resolve().parents[1]
IL17RA = (
    "LRLLDHRALVCSQPGLNCTVKNSTCLDDSWIHPRNLTPSSPKDLQIQLHFAHTQQGDLFPVAHIEWTLQT"
    "DASILYLEGAELSVLQLNTNERLCVRFEFLSKLRHHHRRWRFTFSHFVVDPDQEYEVTVHHLPKPIPDGD"
)


def fixture(motif_path):
    job = build(binder_length=32, targets=[PDL1, IL17RA])
    requirements = Requirements(
        Motif.read(motif_path, "A", "5-7,18-20", None),
        (Contact.parse("A:14,B:40@8"),),
        (Pocket.parse("B:40,95@8"), Pocket.parse("C:10@8")),
    )
    return job, requirements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--requirements", type=Path)
    parser.add_argument(
        "--motif", type=Path, default=ROOT / "examples/design/motif-reference.cif"
    )
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--modes", default="joint,dual,bispecific")
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    paths = defaults("esmfold2")
    parser.add_argument(
        "--gradient-binary",
        type=Path,
        default=paths.get("gradient_binary", ROOT / "build/grad/design_server"),
    )
    parser.add_argument(
        "--ef2-binary",
        type=Path,
        default=paths.get("binary", ROOT / "native/colabfold-cuda/cf-ef2"),
    )
    parser.add_argument("--msa-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)
    models = args.models.split(",")
    modes = args.modes.split(",")
    if set(modes) - {"joint", "dual", "bispecific"}:
        parser.error("Unknown target mode")
    if set(models) - MODELS.keys() or args.gpu < 0 or args.timeout <= 0:
        parser.error("Unknown model, negative GPU or nonpositive timeout")
    job, requirements = fixture(args.motif)
    if args.job:
        job = json.loads(args.job.read_text())
    if args.requirements:
        supplied = Requirements.from_snapshot(json.loads(args.requirements.read_text()))
        if json.dumps(supplied.snapshot(), sort_keys=True) != json.dumps(
            requirements.snapshot(), sort_keys=True
        ):
            parser.error(
                "Requirements must match the documented qualification selection and motif"
            )
    requirements.validate(job)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args.job = output / "fixture-input.json"
    save_report(args.job, job)
    save_report(output / "fixture-requirements.json", requirements.snapshot())
    root = Path(__file__).resolve().parents[1]
    report = {
        "scope": "Execution and constraint gating; not experimental binding",
        "source_sha256": source_digest(root),
        "cases": [],
        "all_complete": False,
    }
    flags = [
        "--motif-structure",
        str(args.motif.resolve()),
        "--motif-residues",
        "5-7,18-20",
        "--contact",
        "A:14,B:40@8",
        "--pocket",
        "B:40,95@8",
        "--pocket",
        "C:10@8",
        "--msa-mode",
        "auto",
        "--msa-cache",
        str(args.msa_cache.resolve()),
    ]
    for model in models:
        for mode in modes:
            name = f"{model}-{mode}"
            directory = output / name
            workflow = "percent_x" if mode == "joint" else "hallucination"
            command = [
                sys.executable,
                "-m",
                "proteinhunters.workflows.generate",
                "--input",
                str(args.job.resolve()),
                "--model",
                model,
                "--workflow",
                workflow,
                "--target-objective",
                mode,
                "--gradient-binary",
                str(args.gradient_binary.resolve()),
                "--gpu",
                str(args.gpu),
                "--designs",
                "1",
                "--cycles",
                "2",
                "--mpnn-samples",
                "2",
                "--hallucination-steps",
                "2",
                "--seed",
                "7",
                "--output",
                str(directory),
                *flags,
            ]
            if model.startswith("esmfold2"):
                command += ["--binary", str(args.ef2_binary.resolve())]
            row = {"case": name, "complete": False, "command": command}
            started = time.perf_counter()
            try:
                row["returncode"] = execute(
                    command, output / (name + ".log"), args.timeout
                )
                summary = json.loads((directory / "summary.json").read_text())
                performance = json.loads(
                    (directory / "campaign/performance.json").read_text()
                )
                candidates = [
                    c
                    for cycle in performance["cycles_detail"]
                    for c in cycle["candidates"]
                ]
                count = {"joint": 1, "dual": 2, "bispecific": 3}[mode]
                assert len(candidates) == 4, "MPNN cycles/samples incomplete"
                for candidate in candidates:
                    assert all(
                        candidate["seq"][position] == aa
                        for position, aa in requirements.fixed.items()
                    )
                    assert len(candidate["context_scores"]) == count
                    for context in candidate["context_scores"].values():
                        checks = context["requirements"]["checks"]
                        assert any(check["kind"] == "motif" for check in checks)
                        if mode != "joint":
                            assert any(
                                check["kind"] == "target_interface" for check in checks
                            )
                if workflow == "hallucination":
                    optimization = next(directory.rglob("optimization.json"))
                    record = json.loads(optimization.read_text())
                    assert all(
                        value > 0 for value in record["distance_restraints"].values()
                    )
                row.update(
                    complete=row["returncode"] == 0
                    and summary["all_complete"]
                    and summary["exports_complete"],
                    accepted=summary["accepted"],
                    candidates_checked=len(candidates),
                    target_contexts=count,
                )
            except (
                OSError,
                ValueError,
                KeyError,
                AssertionError,
                StopIteration,
                subprocess.TimeoutExpired,
            ) as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["seconds"] = time.perf_counter() - started
            report["cases"].append(row)
            save_report(output / "report.json", report)
            print(
                f"{'PASS' if row['complete'] else 'FAIL'} {name}: {row['seconds']:.1f}s",
                flush=True,
            )
    report["source_unchanged"] = source_digest(root) == report["source_sha256"]
    report["all_complete"] = report["source_unchanged"] and all(
        row["complete"] for row in report["cases"]
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
