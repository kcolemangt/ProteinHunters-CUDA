#!/usr/bin/env python3
"""Superpose the designs a comparison produced, arm against arm.

`qualify_design_comparison.py` shows that changing precision replaces a
design's sequence. Sequence identity alone cannot say whether the replacement
is a different fold or the same fold spelled differently, and the protocol in
docs/release.md asks for a structural comparison as well as a sequence one.

This reads the structures those runs already wrote, so it needs no GPU. For
each designer and seed it fits the binder CA trace of every arm onto the
reference arm's and reports the RMSD. The binders are the same length by
construction but carry different sequences, so this is a fold comparison, not
a residue-by-residue one: a low RMSD means the arms converged on one shape, a
high one means precision changed the fold and not only its sequence.
"""

import argparse
import json
import pathlib
import statistics
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from proteinhunters.metrics import _binder_ca  # noqa: E402


def kabsch_rmsd(x, y):
    """CA RMSD in Å after a proper rigid fit of equal-length traces."""
    if x.shape != y.shape:
        return None
    x, y = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    sign = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return float(np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=1))))


def final_structure(run_directory):
    """The last cycle's chosen structure, or the initial one if there is none."""
    runs = sorted(run_directory.glob("campaign/*/run_*"))
    if not runs:
        return None
    run = runs[0]
    cycles = sorted(run.glob("cycle-*"), reverse=True)
    for cycle in cycles:
        candidates = sorted(cycle.glob("candidate-*/holo.cif"))
        if candidates:
            return candidates[0]
    initial = run / "initial" / "holo.cif"
    return initial if initial.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--comparison",
        required=True,
        type=pathlib.Path,
        help="directory a qualify_design_comparison.py run wrote",
    )
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--binder-chain", default="A")
    args = parser.parse_args()

    record_path = args.comparison / "design-comparison-record.json"
    source = json.loads(record_path.read_text())
    reference_arm = source["reference_arm"]
    precisions = source["precisions"]

    rows, unreadable = [], 0
    for result in source["results"]:
        designer, seed = result["designer"], result["seed"]
        traces = {}
        for arm in precisions:
            directory = args.comparison / f"{designer}-seed{seed}-{arm}"
            structure = final_structure(directory)
            if structure is None:
                unreadable += 1
                continue
            try:
                traces[arm] = _binder_ca(structure, args.binder_chain)
            except (ValueError, RuntimeError):
                unreadable += 1
        if reference_arm not in traces:
            continue
        reference, reference_sequence = traces[reference_arm]
        for arm in precisions:
            if arm == reference_arm or arm not in traces:
                continue
            other, other_sequence = traces[arm]
            rows.append(
                {
                    "designer": designer,
                    "seed": seed,
                    "arm": arm,
                    "ca_rmsd_A": kabsch_rmsd(reference, other),
                    "residues": len(reference),
                    "sequence_identity": (
                        sum(a == b for a, b in zip(reference_sequence, other_sequence))
                        / len(reference_sequence)
                        if len(reference_sequence) == len(other_sequence)
                        else None
                    ),
                }
            )

    values = [r["ca_rmsd_A"] for r in rows if r["ca_rmsd_A"] is not None]
    by_designer = {}
    for designer in dict.fromkeys(r["designer"] for r in rows):
        same = [
            r["ca_rmsd_A"]
            for r in rows
            if r["designer"] == designer and r["ca_rmsd_A"] is not None
        ]
        by_designer[designer] = {
            "pairs": len(same),
            "median_ca_rmsd_A": round(statistics.median(same), 3) if same else None,
            "min_ca_rmsd_A": round(min(same), 3) if same else None,
            "max_ca_rmsd_A": round(max(same), 3) if same else None,
        }

    record = {
        "record": "Structural comparison of designs across precision arms",
        "scope": (
            "Binder CA RMSD after a rigid Kabsch fit, each arm against the "
            "reference arm at a matched seed. The binders are the same length "
            "but carry different sequences, so this compares folds, not "
            "residues. It reads structures the design comparison already "
            "wrote and uses no GPU."
        ),
        "source_record": record_path.name,
        "reference_arm": reference_arm,
        "binder_chain": args.binder_chain,
        "pairs": len(rows),
        "unreadable_structures": unreadable,
        "median_ca_rmsd_A": round(statistics.median(values), 3) if values else None,
        "by_designer": by_designer,
        "comparisons": rows,
        "not_established": (
            "Holo structures from the generation workflow only. No apo "
            "refolding, no held-out prediction and no AF3 revalidation, so "
            "this says the arms' folds differ or agree, not that either is "
            "correct."
        ),
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"pairs {len(rows)}, unreadable {unreadable}")
    print(f"median CA RMSD {record['median_ca_rmsd_A']} A")
    for designer, value in by_designer.items():
        print(
            f"  {designer:16s} median {value['median_ca_rmsd_A']:6} A "
            f"range {value['min_ca_rmsd_A']}-{value['max_ca_rmsd_A']} "
            f"over {value['pairs']} pairs"
        )
    print(f"record: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
