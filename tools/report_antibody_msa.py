"""Collect the frozen ten-control MSA study and paired design experiments."""

import argparse
import json
from pathlib import Path
from statistics import mean

from proteinhunters.model_catalog import MODELS
from tools.audit_vhh_controls import assess
from tools.report_vhh_controls import portable
from tools.validate_gpu import save_report


def load_complete(base, folder):
    report = json.loads((base / folder / "report.json").read_text())
    if not report["all_complete"] or not all(
        row["complete"] for row in report["cases"]
    ):
        raise ValueError("Incomplete experiment: " + folder)
    return report


def compact(row):
    return portable({k: v for k, v in row.items() if k != "native_provenance"})


def domain_rmsd(row):
    values = [
        v
        for k, v in row["experimental_ca_rmsd"].items()
        if k.startswith("d") and k.endswith("_framework_ca_rmsd_angstrom")
    ]
    if not values:
        raise ValueError("Missing independent domain framework RMSDs")
    return max(values)


def summarize_controls(rows):
    result = []
    # Use the same one-seed budget in the eleven-model table. AF3's additional
    # seeds are retained separately rather than changing this comparison's unit.
    for model in sorted(MODELS):
        for mode in ("single", "framework", "full"):
            selected = [
                r
                for r in rows
                if (r["model"], r["mode"], r["seed"]) == (model, mode, 111)
            ]
            if len(selected) != 10 or len({r["control"] for r in selected}) != 10:
                raise ValueError("Missing or duplicate model/control condition")
            result.append(
                {
                    "model": model,
                    "mode": mode,
                    "sequences": 10,
                    "framework_ca_plddt_mean": mean(
                        r["regions"]["framework"]["mean_ca_plddt"] for r in selected
                    ),
                    "cdr_ca_plddt_mean": mean(
                        r["regions"]["cdr"]["mean_ca_plddt"] for r in selected
                    ),
                    "max_domain_framework_rmsd_mean_angstrom": mean(
                        domain_rmsd(r) for r in selected
                    ),
                    "by_category": {
                        category: {
                            "framework_ca_plddt_mean": mean(
                                r["regions"]["framework"]["mean_ca_plddt"]
                                for r in selected
                                if r["category"] == category
                            ),
                            "max_domain_framework_rmsd_mean_angstrom": mean(
                                domain_rmsd(r)
                                for r in selected
                                if r["category"] == category
                            ),
                        }
                        for category in ("vhh", "scfv")
                    },
                }
            )
    return result


def collect(base):
    folders = ("vhh-gpu1", "vhh-gpu4", "scfv-gpu1", "scfv-gpu4", "af3-extra-seeds")
    known_reports = [load_complete(base, folder) for folder in folders]
    known = [row for report in known_reports for row in report["cases"]]
    if (
        len(known) != 390
        or len({(r["model"], r["control"], r["seed"], r["mode"]) for r in known}) != 390
    ):
        raise ValueError("Expected 330 matched-model and 60 additional AF3 controls")
    old = load_complete(base, "previous-designs")
    if len(old["cases"]) != 48:
        raise ValueError("Expected 48 fixed-sequence earlier-design predictions")
    campaign_folders = (
        "design-af3",
        "design-boltz2",
        "design-scfv-af3",
        "design-scfv-boltz2",
    )
    campaigns = [load_complete(base, folder) for folder in campaign_folders]
    if sum(len(report["cases"]) for report in campaigns) != 36:
        raise ValueError("Expected 36 matched design campaigns")
    for control in ("example-pdl1", "1ri8", "5jyl"):
        hashes = {
            row["target_components_sha256"]
            for campaign in campaigns
            for row in campaign["cases"]
            if row["control"] == control
        }
        if len(hashes) != 1:
            raise ValueError("Design arms changed the target components or MSA")
    assessments = {}
    for model, suffix in (("alphafold3", "af3"), ("chai1", "chai1")):
        parts = [
            load_complete(base, f"{prefix}-{suffix}")
            for prefix in ("assessment", "assessment-scfv")
        ]
        if len({part["source_sha256"] for part in parts}) != 1:
            raise ValueError("Assessor components used different package sources")
        rows = [row for part in parts for row in part["cases"]]
        if len(rows) != 39 or len({row["case"] for row in rows}) != 39:
            raise ValueError(
                "Expected 36 winners and three parent controls per assessor"
            )
        assessments[model] = {
            "model": model,
            "source_sha256": parts[0]["source_sha256"],
            "component_reports": [
                {k: v for k, v in part.items() if k != "cases"} for part in parts
            ],
            "cases": rows,
        }
    sources = {
        report["source_sha256"]
        for report in known_reports + [old] + campaigns + list(assessments.values())
    }
    if len(sources) != 1:
        raise ValueError("Experiments used different package sources")
    comparison = []
    for campaign in campaigns:
        for control in sorted({row["control"] for row in campaign["cases"]}):
            for mode in ("single", "framework"):
                runs = [
                    r
                    for r in campaign["cases"]
                    if (r["control"], r["mode"]) == (control, mode)
                ]
                if {r["seed"] for r in runs} != {7, 11, 53} or len(runs) != 3:
                    raise ValueError("Incomplete matched generation seeds")
                entry = {
                    "design_model": campaign["model"],
                    "control": control,
                    "mode": mode,
                    "runs": 3,
                    "design_best_iptm_mean": mean(r["best_iptm"] for r in runs),
                    "accepted_unique_sequences_sum": sum(
                        r["accepted_unique_sequences"] for r in runs
                    ),
                }
                for assessor, report in assessments.items():
                    selected = [
                        r
                        for r in report["cases"]
                        if r["case"] in {run["case"] for run in runs}
                    ]
                    if len(selected) != 3:
                        raise ValueError("Missing assessor result")
                    entry[assessor] = {
                        "iptm_mean": mean(r["metrics"]["iptm"] for r in selected),
                        "numeric_screen_passes": sum(
                            r["numeric_screen_passed"] for r in selected
                        ),
                        "apo_atom_plddt_mean": mean(
                            r["metrics"]["apo_binder_plddt"] for r in selected
                        ),
                        "apo_framework_ca_plddt_mean": mean(
                            r["apo"]["regions"]["framework"]["mean_ca_plddt"]
                            for r in selected
                        ),
                    }
                comparison.append(entry)
    fixtures = json.loads((base / "panel/fixtures.json").read_text())
    upstream = []
    for case in fixtures["controls"]:
        name = case["name"]
        directory = base / "upstream-framework-output" / name
        result = {
            "structure": directory / (name + "_model.cif"),
            "confidence": json.loads(
                (directory / (name + "_confidences.json")).read_text()
            ),
            "summary": json.loads(
                (directory / (name + "_summary_confidences.json")).read_text()
            ),
        }
        regions = [
            key
            for key in case["annotation"]["regions"]
            if key in ("whole", "framework", "cdr") or key.endswith("_framework")
        ]
        upstream.append(
            compact(
                {
                    "control": name,
                    "model": "upstream_alphafold3",
                    "mode": "framework",
                    "seed": 111,
                    **assess(result, case, rmsd_regions=regions),
                }
            )
        )
    identities = {}
    for row in known:
        if row["model"] not in identities:
            p = row["native_provenance"]
            identities[row["model"]] = {
                k: p[k]
                for k in (
                    "binary_sha256",
                    "weights_source",
                    "weights_sha256",
                    "weight_files_sha256",
                    "dependencies",
                )
                if k in p
            }
    native_design_predictions = 0
    mpnn_hashes, mpnn_calls = set(), 0
    for folder in campaign_folders:
        for path in (base / folder).glob("*/campaign/**/native/native.json"):
            p = json.loads(path.read_text())
            if p.get("status") == "completed" and p.get("model") in MODELS:
                native_design_predictions += 1
        for path in (base / folder).glob("*/campaign/**/mpnn/redesign.json"):
            record = json.loads(path.read_text())
            if record["model_type"] != "abmpnn" or record["status"] != "completed":
                raise ValueError("An MPNN call did not use completed ABMPNN inference")
            mpnn_hashes.add(record["native_request"]["blob_sha256"])
            mpnn_calls += 1
    if mpnn_calls != 288 or len(mpnn_hashes) != 1:
        raise ValueError("MPNN budget or checkpoint identity differed between runs")
    count = (
        len(known)
        + len(old["cases"])
        + 2 * sum(len(r["cases"]) for r in assessments.values())
        + len(upstream)
        + native_design_predictions
    )
    return {
        "schema_version": 1,
        "date": "2026-11-30",
        "source_sha256": sources.pop(),
        "scope": "Ten known constructs, four fixed earlier designs and paired CDR generation; computational evidence only",
        "artifact_directory": str(base),
        "execution_complete": True,
        "counts": {
            "known_control_predictions": len(known),
            "previous_design_predictions": len(old["cases"]),
            "design_campaigns": 36,
            "candidate_assessments": 576,
            "executed_design_native_predictions_including_initial_and_apo": native_design_predictions,
            "winner_and_parent_assessment_predictions": 156,
            "upstream_framework_predictions": 10,
            "total_executed_structure_predictions": count,
        },
        "model_provenance": identities,
        "mpnn_provenance": {
            "calls": mpnn_calls,
            "samples_per_call": 2,
            "blob_sha256": mpnn_hashes.pop(),
            "model": "native ABMPNN",
        },
        "control_summary_seed111": summarize_controls(known),
        "known_controls": [compact(r) for r in known],
        "previous_designs": [compact(r) for r in old["cases"]],
        "design_comparison": comparison,
        "campaigns": campaigns,
        "assessments": {
            model: {
                **report,
                "cases": [
                    {
                        **row,
                        **{
                            context: compact(row[context])
                            for context in ("apo", "holo")
                        },
                    }
                    for row in report["cases"]
                ],
            }
            for model, report in assessments.items()
        },
        "upstream_framework_controls": upstream,
        "upstream_imports": json.loads(
            (base / "upstream-framework-imports.json").read_text()
        ),
        "limitations": [
            "Known PDB structures can overlap training data; this is not a held-out accuracy benchmark",
            "Five VHHs and five single-chain Fv constructs; 1NQB is a linkerless triabody subunit and its isolated-chain interdomain geometry is not an assembly test",
            "Full MSA means domain-specific homologs with CDRs retained; scFv domain homologs are unpaired and interleaved",
            "A3M insertion letters removed in both aligned conditions; maximum 1024 input rows, further native limits apply",
            "Eleven-model comparison uses seed111; AF3 additionally tested at seeds222 and333",
            "Full esmfold2 uses exact precision in all three conditions; other models use native fast defaults",
            "Design comparison uses two VHH scaffolds and one scFv, two design models and three paired seeds; no universal improvement or affinity claim",
            "Both design arms assessed with identical framework and antigen MSAs; Chai1 is held out from optimization",
            "Numeric screen passes are computational candidates, not experimentally established binders",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    save_report(args.output, collect(args.artifacts.resolve()))


if __name__ == "__main__":
    main()
