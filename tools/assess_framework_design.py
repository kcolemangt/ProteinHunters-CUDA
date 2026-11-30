"""Assess design arms with common framework MSA or masked-template evidence.

Every run winner is selected before assessment. Unmodified parents are retained
as controls. Changing the assessment input between arms would confound sequence
quality with the information given to the assessor, so all receive the same
scaffold homologs with gapped CDRs, or the same masked framework coordinates.
The antibody query is updated for each winner; target evidence stays frozen.
"""

import argparse
import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from proteinhunters.framework_msa import refresh_query
from proteinhunters.layout import defaults
from proteinhunters.metrics import (
    binder_apo_holo_rmsd,
    binder_rg,
    interface_pae_scores,
    native_plddt,
)
from proteinhunters.native import NativeSession
from tools.audit_vhh_controls import assess, prediction_job
from tools.report_cdr_percentx import screening
from tools.validate_gpu import save_report, source_digest


def selected_cases(fixtures, reports):
    parents = {case["name"]: case for case in fixtures["controls"]}
    rows = []
    for report in reports:
        if not report["all_complete"]:
            raise ValueError("Incomplete generation campaign")
        for winner in report["cases"]:
            case = copy.deepcopy(parents[winner["control"]])
            case.pop(
                "reference", None
            )  # The redesigned sequence has no crystal ground truth.
            case["unpaired_msa"] = refresh_query(
                case["alignments"]["framework"],
                case["sequence"],
                winner["best_sequence"],
            )
            case["sequence"] = winner["best_sequence"]
            case["name"] = winner["case"]
            case["design"] = {
                k: winner[k]
                for k in (
                    "model",
                    "control",
                    "mode",
                    "seed",
                    "best_iptm",
                    "accepted_unique_sequences",
                )
            }
            rows.append(case)
    for parent in parents.values():
        case = copy.deepcopy(parent)
        case.pop("reference", None)
        case["unpaired_msa"] = case["alignments"]["framework"]
        case["name"] += "-parent-control"
        case["design"] = None
        rows.append(case)
    if len({case["name"] for case in rows}) != len(rows):
        raise ValueError("Duplicate design assessment case")
    return rows


def assessment_job(case, condition):
    """Supply identical assessor evidence irrespective of the design arm."""
    current = copy.deepcopy(case)
    if condition == "template":
        current.pop("unpaired_msa", None)
    elif condition != "msa":
        raise ValueError("Unknown assessment condition")
    job = prediction_job(current)
    if condition == "template":
        job["sequences"][0]["protein"]["templates"] = [
            current["framework_template"]["entry"]
        ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", default=[])
    parser.add_argument("--model", choices=("alphafold3", "chai1"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--condition", choices=("msa", "template"), default="msa")
    parser.add_argument("--retain-pae", action="store_true")
    parser.add_argument("--parents-only", action="store_true")
    parser.add_argument(
        "--skip-parent-controls",
        action="store_true",
        help="Use previously assessed unchanged parents; assess run winners only",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.runs and not args.parents_only:
        parser.error("Give --runs or --parents-only")
    if args.parents_only and args.skip_parent_controls:
        parser.error("Parent-only and skip-parent controls conflict")
    fixtures = json.loads(args.fixtures.read_text())
    campaigns = [json.loads((path / "report.json").read_text()) for path in args.runs]
    cases = selected_cases(fixtures, campaigns)
    if args.parents_only:
        cases = [case for case in cases if case["design"] is None]
    if args.skip_parent_controls:
        cases = [case for case in cases if case["design"] is not None]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    digest = source_digest(root)
    if any(campaign["source_sha256"] != digest for campaign in campaigns):
        raise ValueError("Design and assessment package sources differ")
    report = {
        "scope": "Common assessor with identical framework/target evidence for both design arms; no binding claim",
        "condition": args.condition,
        "retained_pae": args.retain_pae,
        "model": args.model,
        "source_sha256": digest,
        "seed": 111,
        "recycles": 3,
        "parents_included": not args.skip_parent_controls,
        "cases": [],
        "all_complete": False,
    }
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
    paths = defaults(args.model)
    with NativeSession(
        paths["binary"],
        paths["weights_root"],
        args.model,
        environment={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
    ) as worker:
        for case in cases:
            row = {
                "case": case["name"],
                "design": case["design"],
                "sequence": case["sequence"],
                "complete": False,
            }
            try:
                results, metrics = {}, {}
                for context in ("holo", "apo"):
                    current = copy.deepcopy(case)
                    if context == "apo":
                        current["target"] = None
                        current.pop("target_msa", None)
                    result = worker.predict(
                        json.dumps(assessment_job(current, args.condition)).encode(),
                        output / case["name"] / context,
                        seed=111,
                        recycles=3,
                        steps=200,
                        samples=1,
                    )
                    results[context] = result
                    row[context] = assess(result, current)
                    metrics[context] = native_plddt(
                        result["structure"], result["confidence"]
                    )
                    if args.retain_pae:
                        np.savez_compressed(
                            output / case["name"] / context / "pae.npz",
                            pae=np.asarray(result["confidence"]["pae"]),
                            token_chain_ids=np.asarray(
                                result["confidence"]["token_chain_ids"]
                            ),
                        )
                values = {
                    **interface_pae_scores(
                        np.asarray(results["holo"]["confidence"]["pae"]),
                        results["holo"]["confidence"]["token_chain_ids"],
                        "A",
                    ),
                    "iptm": results["holo"]["summary"]["iptm"],
                    "binder_plddt": metrics["holo"]["binder_plddt"],
                    "complex_plddt": metrics["holo"]["plddt"],
                    "apo_binder_plddt": metrics["apo"]["binder_plddt"],
                    "binder_apo_holo_rmsd_angstrom": binder_apo_holo_rmsd(
                        results["holo"]["structure"], results["apo"]["structure"]
                    ),
                    "radius_of_gyration": binder_rg(
                        results["holo"]["structure"], case["sequence"]
                    ),
                }
                row.update(
                    metrics=values,
                    numeric_screen_passed=screening(values, case["sequence"]),
                    complete=True,
                )
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            report["cases"].append(row)
            save_report(output / "report.json", report)
            print(
                f"{'DONE' if row['complete'] else 'FAIL'} {args.model} {case['name']}: {row.get('metrics', {}).get('iptm', row.get('error'))}",
                flush=True,
            )
    report["source_unchanged"] = source_digest(root) == digest
    report["all_complete"] = (
        report["source_unchanged"]
        and len(report["cases"]) == len(cases)
        and all(row["complete"] for row in report["cases"])
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
