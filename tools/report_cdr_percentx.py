"""Independently assess every run winner of a complete CDR PercentX sweep.

Winners are chosen by design-model ipTM before AF3 sees them. Rejected designs
remain labelled as such. This writes portable assessment fixtures and a compact
run-level report; it never promotes a candidate to an accepted export.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from proteinhunters.initialization import antibody_mask
from proteinhunters.job_spec import build
from tools.benchmark_cdr_percentx import CDRS, paired_difference
from tools.validate_gpu import PDL1, VHH, execute, save_report, source_digest


def read(path):
    return json.loads(path.read_text())


def load_runs(paths):
    reports = [read(path / "report.json") for path in paths]
    if not reports or any(
        not value["all_complete"] or not value["source_unchanged"] for value in reports
    ):
        raise ValueError("Every sweep must complete without source changes")
    first = reports[0]
    if (first["parent"], first["target"], first["cdr_positions"]) != (VHH, PDL1, CDRS):
        raise ValueError("The report expects the shipped VHH–PD-L1 fixture")
    for report in reports:
        for key in (
            "parent",
            "target",
            "cdr_positions",
            "seeds",
            "percents",
            "cycles",
            "mpnn_samples",
            "source_sha256",
            "native_abmpnn_sha256",
        ):
            if report[key] != first[key]:
                raise ValueError("Sweeps use different matched conditions: " + key)
        expected = {
            (percent, seed) for percent in first["percents"] for seed in first["seeds"]
        }
        actual = {(row["percent"], row["seed"]) for row in report["cases"]}
        if (
            len(report["cases"]) != len(expected)
            or actual != expected
            or not all(row["complete"] for row in report["cases"])
        ):
            raise ValueError("Missing, duplicate or failed paired seed/percentage runs")
    if len({report["model"] for report in reports}) != len(reports):
        raise ValueError("Duplicate scoring-model sweep")
    return reports


def assessment_fixture(folder, sequence, model, label):
    job = build(binder_sequence=sequence, targets=[PDL1])
    folder.mkdir(parents=True, exist_ok=False)
    save_report(folder / "prediction_input.json", job)
    (folder / "generated.fasta").write_text(">" + label + "\n" + sequence + "\n")
    save_report(
        folder / "configuration.json",
        {
            "model": model,
            "binder_seq": sequence,
            "target_components_unchanged_sha256": hashlib.sha256(
                json.dumps(job["sequences"][1:], sort_keys=True).encode()
            ).hexdigest(),
            "selected_by_public_threshold": False,
            "generation_selection_failure": "Benchmark run winner selected by ipTM for blind assessment, not an accepted export",
        },
    )


def screening(metrics, sequence):
    """Apply the existing public numerical gates as an independent AF3 screen."""
    values = [
        metrics["iptm"],
        metrics["complex_plddt"],
        metrics["apo_binder_plddt"],
        metrics["binder_apo_holo_rmsd_angstrom"],
        metrics["radius_of_gyration"]["rg_angstrom"],
    ]
    if not np.isfinite(values).all():
        raise ValueError("Incomplete independent quality measurements")
    return bool(
        values[0] > 0.8
        and values[1] > 0.8
        and values[2] > 0.8
        and values[3] < 2.5
        and values[4] <= 20
        and sequence.count("A") / len(sequence) <= 0.2
    )


def aggregate(rows):
    result = []
    for model in sorted({row["model"] for row in rows}):
        selected = [row for row in rows if row["model"] == model]
        for percent in sorted({row["percent"] for row in selected}):
            arm = [row for row in selected if row["percent"] == percent]
            result.append(
                {
                    "model": model,
                    "percent": percent,
                    "runs": len(arm),
                    "mutable_cdr_positions": arm[0]["mutable_cdr_positions"],
                    "design_best_iptm_mean": float(
                        np.mean([row["best_iptm"] for row in arm])
                    ),
                    "design_best_iptm_median": float(
                        np.median([row["best_iptm"] for row in arm])
                    ),
                    "runs_with_accepted_design": sum(
                        row["any_accepted"] for row in arm
                    ),
                    "unique_sequences_mean": float(
                        np.mean([row["unique_sequences"] for row in arm])
                    ),
                    "cdr_mutations_in_best_mean": float(
                        np.mean([row["best_cdr_mutations"] for row in arm])
                    ),
                    "af3_iptm_mean": float(
                        np.mean([row["independent"]["iptm"] for row in arm])
                    ),
                    "af3_iptm_median": float(
                        np.median([row["independent"]["iptm"] for row in arm])
                    ),
                    "af3_ipsae_mean": float(
                        np.mean([row["independent"]["ipsae"] for row in arm])
                    ),
                    "af3_screen_passes": sum(row["af3_screen_passed"] for row in arm),
                }
            )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args(argv)
    reports = load_runs(args.runs)
    root = Path(__file__).resolve().parents[1]
    if reports[0]["source_sha256"] != source_digest(root):
        parser.error("Current package source differs from the sweep source")
    if args.gpu < 0:
        parser.error("Choose a nonnegative physical GPU index")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, folders = [], []
    for report in reports:
        for case in sorted(
            report["cases"], key=lambda row: (row["percent"], row["seed"])
        ):
            row = {
                key: value
                for key, value in case.items()
                if key not in ("best_candidate", "command")
            }
            row["model"] = report["model"]
            _, fixed = antibody_mask(VHH, CDRS, row["percent"])
            if any(row["best_sequence"][index] != aa for index, aa in fixed.items()):
                raise ValueError("Protected winner identities changed")
            folder = output / "fixtures" / row["case"]
            assessment_fixture(folder, row["best_sequence"], row["model"], row["case"])
            rows.append(row)
            folders.append(folder)
    parent = output / "fixtures/parent-control"
    assessment_fixture(parent, VHH, "boltz2", "unmodified-parent-control")
    folders.append(parent)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    command = [
        "env",
        "CUDA_VISIBLE_DEVICES=" + gpu,
        sys.executable,
        "-m",
        "proteinhunters.workflows.predict",
        "--model",
        "alphafold3",
        "--role",
        "independent",
        "--seed",
        "111",
        "--recycles",
        "3",
        "--output",
        str(output / "af3"),
    ]
    for folder in folders:
        command.extend(["--design", str(folder)])
    code = execute(command, output / "af3.log", 1800)
    summary = read(output / "af3/summary.json")
    if code or not summary["all_complete"] or len(summary["rows"]) != len(folders):
        raise RuntimeError("Independent refolding did not complete; inspect af3.log")
    keys = (
        "iptm",
        "ipsae",
        "binder_plddt",
        "complex_plddt",
        "apo_binder_plddt",
        "binder_apo_holo_rmsd_angstrom",
        "radius_of_gyration",
        "interface_residues",
        "backbone_clashes",
        "all_atom_clashes",
        "binder_chain_breaks",
    )
    for index, row in enumerate(rows):
        metrics = read(output / f"af3/design-{index:03d}/metrics.json")
        row["independent"] = {key: metrics.get(key) for key in keys}
        row["af3_screen_passed"] = screening(metrics, row["best_sequence"])
    parent_metrics = read(output / f"af3/design-{len(rows):03d}/metrics.json")
    comparisons = []
    for model in sorted({row["model"] for row in rows}):
        for metric, getter in [
            ("design_best_iptm", lambda row: row["best_iptm"]),
            ("independent_af3_iptm", lambda row: row["independent"]["iptm"]),
        ]:
            low = {
                row["seed"]: getter(row)
                for row in rows
                if row["model"] == model and row["percent"] == 25
            }
            high = {
                row["seed"]: getter(row)
                for row in rows
                if row["model"] == model and row["percent"] == 100
            }
            comparisons.append(
                {
                    "model": model,
                    "metric": metric,
                    "low_percent": 25,
                    "high_percent": 100,
                    **paired_difference(low, high),
                }
            )
    save_report(
        output / "report.json",
        {
            "scope": "One VHH–PD-L1 pair, matched seeds, fixed CDR-mask selection; computational quality, not binding",
            "source_sha256": source_digest(root),
            "gpu": args.gpu,
            "all_complete": True,
            "conditions": {
                key: reports[0][key]
                for key in (
                    "parent",
                    "target",
                    "cdr_positions",
                    "seeds",
                    "percents",
                    "cycles",
                    "mpnn_samples",
                    "cdr_mask_seed",
                    "mpnn_checkpoint",
                    "native_abmpnn_sha256",
                )
            },
            "independent_model": "alphafold3",
            "independent_seed": 111,
            "independent_recycles": 3,
            "independent_selection": "Highest design-model ipTM among all candidates in each run; ties use first occurrence; AF3 never selects the candidate",
            "parent_control": {key: parent_metrics.get(key) for key in keys},
            "parent_af3_screen_passed": screening(parent_metrics, VHH),
            "aggregate": aggregate(rows),
            "paired_100_vs_25": comparisons,
            "runs": rows,
            "limitations": [
                "Only one framework, target and CDR definition; five seed pairs per scoring model",
                "PercentX changes both initial masking and the positions allowed to mutate through MPNN",
                "Mask seed 111 is fixed; different mask selections have not been swept",
                "Bootstrap intervals are exploratory seed-level intervals, not target-level generalization",
                "AF3 screens are computational predictions, not experimental validation",
            ],
        },
    )
    print(output / "report.json")


if __name__ == "__main__":
    main()
