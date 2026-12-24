#!/usr/bin/env python3
"""Run a design several times at different seeds and keep the run with the best first prediction.

    python tools/best_of_n.py --seeds 11,12 --steps 50 --output RUNS -- \\
        --workflow hallucination --model boltz2 ... (the rest of a generate command)

Everything after `--` is passed to `python -m proteinhunters.workflows.generate`. This tool adds
`--seed S`, `--output RUNS/seed-S` and, with --steps, `--hallucination-steps N`, so do not
repeat those. Runs go one after another; give each its own GPU through the environment
(CUDA_VISIBLE_DEVICES) if you start several copies.

Selection uses `cycle_0_iptm`, the ipTM of the first prediction of the hallucinated sequence,
which is available before MPNN. It is the only supported metric. This is experimental: it is not a
default and no accuracy claim is made here. Every run is kept; a failed run is recorded and never
dropped. RUNS/selection.json lists all candidates and the choice, and RUNS/selected links to the
chosen run.

Exit status: 0 a run was selected, 1 every run failed, 2 invalid arguments.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

SELECTION_METRIC = "cycle_0_iptm"


def best_candidate(candidates):
    """The completed candidate with the highest metric; ties go to the earlier seed."""
    complete = [
        c
        for c in candidates
        if c["returncode"] == 0 and c[SELECTION_METRIC] is not None
    ]
    return (
        max(complete, key=lambda c: (c[SELECTION_METRIC], -candidates.index(c)))
        if complete
        else None
    )


def read_metric(run_dir):
    for path in sorted(Path(run_dir).rglob("summary_all_runs.csv")):
        with path.open(newline="") as stream:
            row = next(csv.DictReader(stream), None)
        if row and row.get(SELECTION_METRIC) not in (None, ""):
            return float(row[SELECTION_METRIC])
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--seeds", required=True, help="comma-separated seeds, at least two"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        help="hallucination steps per run (50 is the measured fast setting)",
    )
    parser.add_argument("generate_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    generate = (
        args.generate_args[1:]
        if args.generate_args[:1] == ["--"]
        else args.generate_args
    )
    try:
        seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must be integers")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("best-of-N needs at least two distinct seeds")
    for flag in ("--seed", "--output", "--hallucination-steps"):
        if flag in generate:
            parser.error(f"do not pass {flag} after --; this tool sets it")
    if not generate:
        parser.error("put the generate arguments after --")

    args.output.mkdir(parents=True, exist_ok=True)
    candidates = []
    for seed in seeds:
        run_dir = args.output / f"seed-{seed}"
        command = [
            sys.executable,
            "-m",
            "proteinhunters.workflows.generate",
            *generate,
            "--seed",
            str(seed),
            "--output",
            str(run_dir),
        ]
        if args.steps is not None:
            command += ["--hallucination-steps", str(args.steps)]
        status = subprocess.run(command, env=os.environ, check=False).returncode
        candidates.append(
            {
                "seed": seed,
                "directory": str(run_dir),
                "returncode": status,
                SELECTION_METRIC: read_metric(run_dir) if status == 0 else None,
            }
        )
    best = best_candidate(candidates)
    record = {
        "metric": SELECTION_METRIC,
        "steps": args.steps,
        "candidates": candidates,
        "selected_seed": best["seed"] if best else None,
    }
    (args.output / "selection.json").write_text(json.dumps(record, indent=1) + "\n")
    if best is None:
        print("every run failed or produced no " + SELECTION_METRIC, file=sys.stderr)
        return 1
    link = args.output / "selected"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(Path(best["directory"]).name)
    print(
        f"selected seed {best['seed']} ({SELECTION_METRIC} {best[SELECTION_METRIC]:.3f}) of "
        + ", ".join(f"{c['seed']}:{c[SELECTION_METRIC]}" for c in candidates)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
