"""Matched-seed antibody CDR PercentX sweep using the shipped VHH–PD-L1 fixture.

Run one model per explicitly selected GPU. Public filters and apo checks stay
unchanged. A run, not an individual MPNN sample, is the independent unit. The
CDR mask uses the existing fixed seed 111; --seed varies antibody MPNN sampling.
This is a one-pair computational pilot, not an affinity experiment.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from proteinhunters.initialization import antibody_mask, cdr_positions
from proteinhunters.model_catalog import MODELS
from tools.validate_gpu import PDL1, VHH, execute, save_report, source_digest

CDRS = "27-34,52-59,98-118"


def summarize_run(folder, percent):
    summary = json.loads((folder / "summary.json").read_text())
    performance = json.loads((folder / "campaign/performance.json").read_text())
    cycles = performance["cycles_detail"]
    candidates = [candidate for cycle in cycles for candidate in cycle["candidates"]]
    if not candidates or not summary["all_complete"]:
        raise ValueError("Incomplete design run")
    _, fixed = antibody_mask(VHH, CDRS, percent)
    cdr = cdr_positions(CDRS, len(VHH))
    unique = {}
    for candidate in candidates:
        sequence = candidate["seq"]
        if len(sequence) != len(VHH) or any(
            sequence[i] != aa for i, aa in fixed.items()
        ):
            raise ValueError("A protected framework/CDR identity changed")
        if not np.isfinite(
            [candidate["iptm"], candidate["plddt"], candidate["ipsae"]]
        ).all():
            raise ValueError("Nonfinite candidate confidence")
        unique.setdefault(sequence, candidate)
    best = max(candidates, key=lambda candidate: candidate["iptm"])
    return {
        "complete": True,
        "cycles": len(cycles),
        "candidates": len(candidates),
        "unique_sequences": len(unique),
        "accepted_unique_sequences": summary["unique_accepted_sequences"],
        "any_accepted": summary["accepted"] > 0,
        "mean_unique_iptm": float(
            np.mean([value["iptm"] for value in unique.values()])
        ),
        "best_iptm": best["iptm"],
        "best_ipsae": best["ipsae"],
        "best_plddt": best["plddt"],
        "best_sequence": best["seq"],
        "best_cdr_mutations": sum(best["seq"][i] != VHH[i] for i in cdr),
        "mutable_cdr_positions": len(VHH) - len(fixed),
        "framework_and_protected_cdr_verified": True,
        "best_candidate": best,
        "target_components_sha256": summary["target_components_unchanged_sha256"],
    }


def paired_difference(low, high):
    """Report paired run-level differences with a seeded bootstrap interval."""
    if set(low) != set(high) or not low:
        raise ValueError("Paired arms must contain the same nonempty seed set")
    differences = np.array(
        [high[seed] - low[seed] for seed in sorted(low)], dtype=float
    )
    if not np.isfinite(differences).all():
        raise ValueError("Finite paired scores required")
    rng = np.random.default_rng(111)
    means = rng.choice(differences, (10000, len(differences)), replace=True).mean(
        axis=1
    )
    return {
        "seeds": len(differences),
        "mean_high_minus_low": float(differences.mean()),
        "bootstrap_95_interval": np.quantile(means, [0.025, 0.975]).tolist(),
        "high_wins": int(np.sum(differences > 0)),
        "low_wins": int(np.sum(differences < 0)),
        "ties": int(np.sum(differences == 0)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="7,11,23,37,53")
    parser.add_argument("--percents", default="25,50,75,100")
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--mpnn-samples", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)
    seeds = [int(value) for value in args.seeds.split(",")]
    percents = [int(value) for value in args.percents.split(",")]
    if (
        args.gpu < 0
        or min(seeds) < 0
        or min(args.cycles, args.mpnn_samples, args.timeout) < 1
        or not all(0 < percent <= 100 for percent in percents)
        or len(set(seeds)) != len(seeds)
        or len(set(percents)) != len(percents)
    ):
        parser.error("Invalid GPU, budget, seeds or PercentX settings")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "native/colabfold-cuda/mpnn/weights/abmpnn.bin"
    report = {
        "scope": "Matched-seed one-pair computational CDR masking pilot; no binding claim",
        "model": args.model,
        "gpu": args.gpu,
        "seeds": seeds,
        "percents": percents,
        "cycles": args.cycles,
        "mpnn_samples": args.mpnn_samples,
        "source_sha256": source_digest(root),
        "parent": VHH,
        "target": PDL1,
        "cdr_positions": CDRS,
        "cdr_mask_seed": 111,
        "mpnn_checkpoint": "abmpnn",
        "native_abmpnn_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint.is_file()
        else None,
        "cases": [],
        "all_complete": False,
    }
    save_report(output / "report.json", report)
    for seed in seeds:
        order = list(percents)
        random.Random(seed).shuffle(order)
        for percent in order:
            name = f"{args.model}-p{percent}-s{seed}"
            folder = output / name
            command = [
                sys.executable,
                "-m",
                "proteinhunters.workflows.generate",
                "--model",
                args.model,
                "--workflow",
                "percent_x",
                "--target-seq",
                PDL1,
                "--binder-seq",
                VHH,
                "--binder-type",
                "antibody",
                "--no-framework-template",
                "--cdr-positions",
                CDRS,
                "--cdr-percent-x",
                str(percent),
                "--mpnn-model",
                "abmpnn",
                "--designs",
                "1",
                "--cycles",
                str(args.cycles),
                "--mpnn-samples",
                str(args.mpnn_samples),
                "--seed",
                str(seed),
                "--gpu",
                str(args.gpu),
                "--output",
                str(folder),
            ]
            row = {
                "case": name,
                "seed": seed,
                "percent": percent,
                "complete": False,
                "folder": str(folder),
                "command": command,
            }
            started = time.perf_counter()
            try:
                row["returncode"] = execute(
                    command, output / (name + ".log"), args.timeout
                )
                row.update(summarize_run(folder, percent))
                row["complete"] = (
                    row["returncode"] == 0
                    and row["cycles"] == args.cycles
                    and row["candidates"] == args.cycles * args.mpnn_samples
                )
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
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
