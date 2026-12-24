#!/usr/bin/env python3
"""Compare complete designs across precision arms at matched inputs.

`qualify_design_stability.py` covers the gradient half of the protocol in
docs/release.md: it shows that one fixed pseudo-sequence gives repeatable
gradients that agree across precision and graph mode. Agreeing gradients do
not establish agreeing designs. This tool runs the design half. For each
designer and seed it runs the full generation workflow once per precision
arm, holding the target, binder length, MSA mode, optimizer settings and seed
fixed, and compares the sequences and interface metrics that come out.

It is resumable: a run whose summary.json already exists is reused, so the
matrix can be widened without repeating work. Every run takes the shared GPU
lease when one is given, so it interleaves with other schedulers.
"""

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def identity(a, b):
    """Fraction of positions where two equal-length sequences agree."""
    if not a or not b or len(a) != len(b):
        return None
    return sum(x == y for x, y in zip(a, b)) / len(a)


def run_one(args, designer, seed, precision, directory):
    """Run one design campaign, or reuse a completed one."""
    summary = directory / "summary.json"
    if summary.is_file():
        try:
            return json.loads(summary.read_text()), 0.0, True
        except ValueError:
            pass
    command = [
        sys.executable,
        "-m",
        "proteinhunters.workflows.generate",
        "--model",
        designer,
        "--workflow",
        args.workflow,
        "--gpu",
        args.gpu,
        "--target-seq",
        args.target_seq,
        "--binder-length",
        str(args.binder_length),
        "--designs",
        str(args.designs),
        "--cycles",
        str(args.cycles),
        "--seed",
        str(seed),
        "--msa-mode",
        args.msa_mode,
        "--hallucination-precision",
        precision,
        "--output",
        str(directory),
    ]
    if args.lease:
        command = ["flock", args.lease] + command
    started = time.monotonic()
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=args.timeout
    )
    seconds = time.monotonic() - started
    if not summary.is_file():
        (directory.parent / f"{directory.name}.failed.log").write_text(
            (completed.stdout or "") + (completed.stderr or "")
        )
        return None, seconds, False
    return json.loads(summary.read_text()), seconds, False


def design_fields(summary):
    """Lift the comparable fields out of one campaign summary."""
    designs = (summary or {}).get("designs") or []
    if not designs:
        return None
    first = designs[0]
    last_cycle = max(
        (
            int(k.split("_")[1])
            for k in first
            if k.startswith("cycle_") and k.split("_")[1].isdigit()
        ),
        default=0,
    )
    return {
        "sequence": first.get(f"cycle_{last_cycle}_sequence")
        or first.get("best_sequence"),
        "iptm": first.get(f"cycle_{last_cycle}_iptm"),
        "ipsae": first.get(f"cycle_{last_cycle}_ipsae"),
        "plddt": first.get(f"cycle_{last_cycle}_plddt"),
        "best_score": first.get("best_score"),
        "accepted": summary.get("accepted"),
        "cycle": last_cycle,
    }


def compare(reference, other):
    """Compare one precision arm against the reference arm."""
    if not reference or not other:
        return None
    out = {"sequence_identity": identity(reference["sequence"], other["sequence"])}
    out["same_sequence"] = reference["sequence"] == other["sequence"]
    for field in ("iptm", "ipsae", "plddt", "best_score"):
        a, b = reference.get(field), other.get(field)
        out[f"delta_{field}"] = None if a is None or b is None else b - a
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--target-seq", required=True)
    parser.add_argument("--target-name", default="target")
    parser.add_argument(
        "--designers", required=True, help="comma-separated designer names"
    )
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument(
        "--precisions", default="bf16,tf32,fp32", help="first is the reference arm"
    )
    parser.add_argument("--workflow", default="hallucination")
    parser.add_argument("--binder-length", type=int, default=64)
    parser.add_argument("--designs", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--msa-mode", default="single")
    parser.add_argument(
        "--lease", default=None, help="GPU lease file to flock around every run"
    )
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    designers = [d for d in args.designers.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    precisions = [p for p in args.precisions.split(",") if p]
    reference_arm = precisions[0]
    args.output.mkdir(parents=True, exist_ok=True)

    record = {
        "record": "ProteinHunters-CUDA design comparison across precision arms",
        "scope": (
            "The design half of the gradient-and-design protocol. Inputs are "
            "matched across arms: same target, binder length, seed, MSA mode "
            "and optimizer settings, varying only the hallucination precision. "
            "It establishes whether precision changes the designs that come "
            "out, which agreeing gradients alone do not establish."
        ),
        "gpu": args.gpu,
        "target": {"name": args.target_name, "length": len(args.target_seq)},
        "binder_length": args.binder_length,
        "workflow": args.workflow,
        "designs": args.designs,
        "cycles": args.cycles,
        "msa_mode": args.msa_mode,
        "reference_arm": reference_arm,
        "seeds": seeds,
        "precisions": precisions,
        "results": [],
    }

    for designer in designers:
        for seed in seeds:
            arms, reused_any = {}, False
            for precision in precisions:
                directory = args.output / f"{designer}-seed{seed}-{precision}"
                summary, seconds, reused = run_one(
                    args, designer, seed, precision, directory
                )
                reused_any = reused_any or reused
                fields = design_fields(summary)
                arms[precision] = fields
                status = "reused" if reused else ("ok" if fields else "FAILED")
                print(
                    f"{designer:16s} seed {seed} {precision:5s} {status:7s} "
                    f"{seconds:6.1f}s "
                    + (
                        f"iptm {fields['iptm']:.3f}"
                        if fields and fields.get("iptm") is not None
                        else ""
                    ),
                    flush=True,
                )
            entry = {
                "designer": designer,
                "seed": seed,
                "arms": arms,
                "reused": reused_any,
            }
            entry["comparisons"] = {
                p: compare(arms.get(reference_arm), arms.get(p))
                for p in precisions
                if p != reference_arm
            }
            record["results"].append(entry)
            (args.output / "design-comparison-record.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )

    # Roll the per-run comparisons up per designer.
    summary_by_designer = {}
    for designer in designers:
        rows = [r for r in record["results"] if r["designer"] == designer]
        per_arm = {}
        for precision in precisions:
            if precision == reference_arm:
                continue
            ids = [
                r["comparisons"][precision]["sequence_identity"]
                for r in rows
                if r["comparisons"].get(precision)
                and r["comparisons"][precision]["sequence_identity"] is not None
            ]
            deltas = [
                r["comparisons"][precision]["delta_iptm"]
                for r in rows
                if r["comparisons"].get(precision)
                and r["comparisons"][precision]["delta_iptm"] is not None
            ]
            per_arm[precision] = {
                "runs": len(ids),
                "identical_sequences": sum(
                    1
                    for r in rows
                    if r["comparisons"].get(precision)
                    and r["comparisons"][precision]["same_sequence"]
                ),
                "median_sequence_identity": statistics.median(ids) if ids else None,
                "median_delta_iptm": statistics.median(deltas) if deltas else None,
                "max_abs_delta_iptm": max((abs(d) for d in deltas), default=None),
            }
        failures = sum(1 for r in rows for p in precisions if r["arms"].get(p) is None)
        summary_by_designer[designer] = {"arms": per_arm, "failed_runs": failures}
    record["by_designer"] = summary_by_designer
    record["failed_runs"] = sum(v["failed_runs"] for v in summary_by_designer.values())
    out = args.output / "design-comparison-record.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nrecord: {out}")
    print(f"failed runs: {record['failed_runs']}")
    return 1 if record["failed_runs"] else 0


if __name__ == "__main__":
    sys.exit(main())
