"""Paired CDR design campaigns with and without framework MSA or template evidence.

Targets, starting binder, mask, MPNN seeds and budgets are matched. Run winners
are selected by the design model before separate assessment. Quality filters
are unchanged, and sequence/alignment invariants are checked for every fold.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from proteinhunters.framework_msa import aligned_records
from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.model_catalog import MODELS
from tools.audit_vhh_controls import prediction_job
from tools.validate_gpu import execute, save_report, source_digest


def summarize(folder, case, mode, cycles, samples):
    summary = json.loads((folder / "summary.json").read_text())
    performance = json.loads((folder / "campaign/performance.json").read_text())
    candidates = [
        row for cycle in performance["cycles_detail"] for row in cycle["candidates"]
    ]
    if not summary["all_complete"] or len(candidates) != cycles * samples:
        raise ValueError("Incomplete generation budget")
    framework = case["annotation"]["regions"]["framework"]
    cdr = set(case["annotation"]["regions"]["cdr"])
    fixed = set(range(len(case["sequence"]))) - cdr
    for row in candidates:
        seq = row["seq"]
        if len(seq) != len(case["sequence"]) or any(
            seq[p] != case["sequence"][p] for p in fixed
        ):
            raise ValueError("Protected framework/linker identities changed")
    reference_rows = aligned_records(case["alignments"]["framework"], case["sequence"])[
        1:
    ]
    folds = 0
    for path in folder.glob("campaign/**/prediction_input.json"):
        job = json.loads(path.read_text())
        protein = job["sequences"][0]["protein"]
        msa = protein.get("unpairedMsa") or ""
        expected_templates = (
            [case["framework_template"]["entry"]] if mode == "template" else []
        )
        if protein.get("templates", []) != expected_templates:
            raise ValueError("Unexpected or changed framework template evidence")
        if mode == "framework":
            records = aligned_records(msa, protein["sequence"])
            if records[1:] != reference_rows or any(
                row[p] != "-" for _, row in records[1:] for p in cdr
            ):
                raise ValueError("Framework homologs changed or CDR information leaked")
            if any(protein["sequence"][p] != case["sequence"][p] for p in framework):
                raise ValueError("Prediction query changed a framework identity")
        elif msa:
            raise ValueError("Unexpected binder MSA in the single-sequence design arm")
        folds += 1
    if folds < 1 + cycles * samples:
        # Identical candidates may legitimately reuse a cached native fold.
        unique = len({r["seq"] for r in candidates})
        if folds < unique:
            raise ValueError("Missing retained candidate prediction inputs")
    winner = max(candidates, key=lambda row: row["iptm"])
    return {
        "complete": True,
        "candidates": len(candidates),
        "verified_prediction_inputs": folds,
        "all_sequence_and_alignment_invariants_passed": True,
        "best_sequence": winner["seq"],
        "best_iptm": winner["iptm"],
        "best_plddt": winner["plddt"],
        "accepted_unique_sequences": summary["unique_accepted_sequences"],
        "target_components_sha256": summary["target_components_unchanged_sha256"],
        "unique_sequences": len({row["seq"] for row in candidates}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--conditioning", choices=("msa", "template"), default="msa")
    parser.add_argument("--seeds", default="7,11,53")
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if (
        len(set(seeds)) != len(seeds)
        or min(seeds) < 0
        or min(args.cycles, args.samples) < 1
    ):
        parser.error("Invalid seeds or design budget")
    fixtures = json.loads(args.fixtures.read_text())
    if args.conditioning == "template" and (
        args.model not in FRAMEWORK_TEMPLATE_MODELS
        or any("framework_template" not in c for c in fixtures["controls"])
    ):
        parser.error(
            "Template comparison requires a compatible model and frozen framework templates"
        )
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": fixtures["scope"],
        "model": args.model,
        "conditioning": args.conditioning,
        "cycles": args.cycles,
        "samples": args.samples,
        "precision": "exact" if args.model == "esmfold2" else "fast",
        "source_sha256": source_digest(root),
        "selection": "Highest design-model ipTM before independent assessment",
        "target_msa": "Identical frozen antigen MSA in both design conditions",
        "cdr_percent_x": 100,
        "cdr_mask_seed": 111,
        "mpnn": "Native ABMPNN, matched derived seeds",
        "seeds": seeds,
        "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
        "cases": [],
        "all_complete": False,
    }
    save_report(output / "report.json", report)
    for case in fixtures["controls"]:
        input_dir = output / "inputs" / case["name"]
        input_dir.mkdir(parents=True)
        save_report(input_dir / "input.json", prediction_job(case))
        (input_dir / "framework.a3m").write_text(case["alignments"]["framework"])
        cdrs = ",".join(
            f"{a}-{b}"
            for domain in case["annotation"]["domains"]
            for a, b in domain["cdrs"].values()
        )
        for seed in seeds:
            modes = [
                "single",
                "framework" if args.conditioning == "msa" else "template",
            ]
            random.Random(seed).shuffle(modes)
            for mode in modes:
                name = f"{args.model}-{case['name']}-{mode}-s{seed}"
                folder = output / name
                command = [
                    sys.executable,
                    "-m",
                    "proteinhunters.workflows.generate",
                    "--model",
                    args.model,
                    "--workflow",
                    "percent_x",
                    "--input",
                    str(input_dir / "input.json"),
                    "--binder-seq",
                    case["sequence"],
                    "--binder-type",
                    "antibody",
                    "--cdr-positions",
                    cdrs,
                    "--cdr-percent-x",
                    "100",
                    "--mpnn-model",
                    "abmpnn",
                    "--designs",
                    "1",
                    "--cycles",
                    str(args.cycles),
                    "--mpnn-samples",
                    str(args.samples),
                    "--seed",
                    str(seed),
                    "--gpu",
                    str(args.gpu),
                    "--retention",
                    "debug",
                    "--generation-recycles",
                    "3",
                    "--output",
                    str(folder),
                ]
                if mode == "framework":
                    command += ["--framework-msa", str(input_dir / "framework.a3m")]
                if mode == "single":
                    command.append("--no-framework-template")
                if mode == "template":
                    source = case["framework_template"]
                    command += [
                        "--framework-template",
                        source["path"],
                        "--framework-template-chain",
                        source["chain"],
                        "--framework-template-positions",
                        ",".join(
                            str(p + 1)
                            for p in case["annotation"]["regions"]["framework"]
                        ),
                    ]
                if args.model == "esmfold2":
                    command.append("--exact")
                row = {
                    "case": name,
                    "control": case["name"],
                    "mode": mode,
                    "model": args.model,
                    "seed": seed,
                    "folder": str(folder),
                    "command": command,
                    "complete": False,
                }
                started = time.perf_counter()
                try:
                    code = execute(command, output / (name + ".log"), 1800)
                    if code:
                        raise RuntimeError("Generation exited with status " + str(code))
                    row.update(summarize(folder, case, mode, args.cycles, args.samples))
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                row["seconds"] = time.perf_counter() - started
                report["cases"].append(row)
                save_report(output / "report.json", report)
                print(
                    f"{'DONE' if row['complete'] else 'FAIL'} {name}: {row.get('best_iptm', row.get('error'))}",
                    flush=True,
                )
    report["source_unchanged"] = source_digest(root) == report["source_sha256"]
    report["all_complete"] = (
        report["source_unchanged"]
        and len(report["cases"]) == 2 * len(seeds) * len(fixtures["controls"])
        and all(row["complete"] for row in report["cases"])
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
