"""Keep design-template and validation-template comparisons separate."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import gemmi
import numpy as np

from proteinhunters.constraints import _aligned_rmsd
from proteinhunters.metrics import interface_pae_scores
from tools.benchmark_af3_template_validation import (
    framework_rmsd,
    load_cases,
    verify_native,
    without_template,
)
from tools.report_all_designer_msa import CONTEXTS, SEEDS, paired_statistics
from tools.validate_gpu import save_report


def experimental_rmsd(path, case):
    reference = case.get("reference")
    if not reference:
        return {}
    chain = gemmi.read_structure(str(path))[0]["A"]
    atoms = [next(a for a in residue if a.name == "CA") for residue in chain]
    xyz = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in atoms])
    positions, expected = reference["indices"], np.asarray(reference["ca"])
    out = {}
    for region in ("whole", "framework", "cdr"):
        mask = set(case["annotation"]["regions"][region])
        selected = [i for i, p in enumerate(positions) if p in mask]
        if len(selected) >= 3:
            out[region] = _aligned_rmsd(
                xyz[[positions[i] for i in selected]], expected[selected]
            )
    return out


def arm_summary(rows, condition):
    metrics = [r["assessments"][condition]["metrics"] for r in rows]
    if not metrics or any(
        not math.isfinite(m[k])
        for m in metrics
        for k in ("iptm", "ipsae", "binder_plddt")
    ):
        raise ValueError("Finite complete validation metrics required")
    return {
        "sequences": len(rows),
        "iptm_mean": mean(m["iptm"] for m in metrics),
        "ipsae_mean": mean(m["ipsae"] for m in metrics),
        "iptm_gt_0_7": sum(m["iptm"] > 0.7 for m in metrics),
        "ipsae_gt_0_6": sum(m["ipsae"] > 0.6 for m in metrics),
        "numeric_screen_passes": sum(
            r["assessments"][condition]["numeric_screen_passed"] for r in rows
        ),
        "bound_binder_plddt_mean_0_100": 100 * mean(m["binder_plddt"] for m in metrics),
        "apo_binder_plddt_mean_0_100": 100
        * mean(m["apo_binder_plddt"] for m in metrics),
        "framework_ca_plddt_mean_0_100": mean(
            r["assessments"][condition]["holo"]["regions"]["framework"]["mean_ca_plddt"]
            for r in rows
        ),
        "cdr_ca_plddt_mean_0_100": mean(
            r["assessments"][condition]["holo"]["regions"]["cdr"]["mean_ca_plddt"]
            for r in rows
        ),
        "framework_to_parent_rmsd_mean_angstrom": mean(
            r["assessments"][condition]["holo"]["framework_to_parent_rmsd_angstrom"]
            for r in rows
        ),
    }


def collect(study, artifacts, design_report, allow_partial=False):
    expected = {
        case["name"]: (case, old, control) for case, old, control in load_cases(study)
    }
    files = {p.parent.name: p for p in (artifacts / "cases").glob("*/result.json")}
    missing = sorted(set(expected) - set(files))
    if set(files) - set(expected) or missing and not allow_partial:
        raise ValueError("Missing or unexpected validation cases")
    rows, parents, identities, sources = [], [], set(), set()
    for name in sorted(files):
        raw = json.loads(files[name].read_text())
        case, old, control = expected[name]
        if not raw["complete"] or raw["sequence"] != case["sequence"]:
            raise ValueError("Incomplete or changed validation sequence")
        sources.add(raw["source_sha256"])
        assessments = {}
        for condition, values in (("single", raw["single"]), ("template", old)):
            packet = {
                "metrics": values["metrics"],
                "numeric_screen_passed": values["numeric_screen_passed"],
            }
            for context in ("holo", "apo"):
                structure = values[context]["structure"]
                directory = Path(structure).parent
                native = json.loads((directory / "native.json").read_text())
                expected_native = json.loads(
                    (Path(old[context]["structure"]).parent / "native.json").read_text()
                )
                verify_native(native, expected_native)
                identities.add((native["binary_sha256"], native["weights_sha256"]))
                job = json.loads((directory / "prediction_input.json").read_text())
                original = json.loads(
                    (
                        Path(old[context]["structure"]).parent / "prediction_input.json"
                    ).read_text()
                )
                if job != (
                    without_template(original) if condition == "single" else original
                ):
                    raise ValueError("Inputs changed beyond the antibody template")
                if job["sequences"][0]["protein"]["sequence"] != case["sequence"]:
                    raise ValueError("AF3 query differs between assessment conditions")
                packet[context] = {
                    "regions": values[context]["regions"],
                    "framework_to_parent_rmsd_angstrom": framework_rmsd(
                        structure, case["framework_template"]["entry"]
                    ),
                    "experimental_ca_rmsd_angstrom": experimental_rmsd(structure, case)
                    if case["design"] is None
                    else {},
                }
                if context == "holo":
                    summary = json.loads(
                        (directory / "model_summary_confidences.json").read_text()
                    )
                    if summary["iptm"] != values["metrics"]["iptm"]:
                        raise ValueError("ipTM differs from retained native summary")
                    with np.load(directory / "pae.npz", allow_pickle=False) as data:
                        scores = interface_pae_scores(
                            data["pae"], data["token_chain_ids"], "A"
                        )
                    if any(
                        abs(v - values["metrics"][k]) > 1e-12 for k, v in scores.items()
                    ):
                        raise ValueError("ipSAE differs from saved PAE")
            assessments[condition] = packet
        row = {
            "case": name,
            "control": control,
            "sequence": case["sequence"],
            "design": case["design"],
            "assessments": assessments,
        }
        (parents if case["design"] is None else rows).append(row)
    if rows and (len(identities) != 1 or len(sources) != 1):
        raise ValueError("Validation inference identity or source changed")
    # Design comparison: both sets receive the SAME template-assisted AF3 assessor.
    design_comparison = []
    for row in design_report["summary"]:
        arm = row["assessments"]["template"]["arms"]
        design_comparison.append(
            {
                "model": row["model"],
                "without_design_template": arm["single"],
                "with_design_template": arm["template"],
                "paired_iptm": row["assessments"]["template"]["paired_iptm"],
            }
        )
    # Validation comparison: assess identical winners from the default template-design arm.
    validation = []
    for designer in [r["model"] for r in design_report["summary"]]:
        selected = [
            r
            for r in rows
            if r["design"]["model"] == designer and r["design"]["mode"] == "template"
        ]
        if len(selected) != 9:
            continue
        lookup = {(r["control"], r["design"]["seed"]): r for r in selected}
        if set(lookup) != {(c, s) for c in CONTEXTS for s in SEEDS}:
            raise ValueError("Incomplete matched validation seed/context grid")
        pairs = [
            {
                "control": c,
                "seed": s,
                "single": lookup[c, s]["assessments"]["single"]["metrics"]["iptm"],
                "framework": lookup[c, s]["assessments"]["template"]["metrics"]["iptm"],
            }
            for c in CONTEXTS
            for s in SEEDS
        ]
        validation.append(
            {
                "designer": designer,
                "single": arm_summary(selected, "single"),
                "template": arm_summary(selected, "template"),
                "paired_iptm": {
                    k.replace("framework", "template"): v
                    for k, v in paired_statistics(pairs).items()
                },
            }
        )
    totals = {}
    for design_mode in ("single", "template"):
        selected = [r for r in rows if r["design"]["mode"] == design_mode]
        if selected:
            totals[design_mode] = {
                c: arm_summary(selected, c) for c in ("single", "template")
            }
    worker_states = [
        json.loads(p.read_text()) for p in artifacts.glob("worker-gpu*.json")
    ]
    return {
        "execution_complete": not missing,
        "date": "2026-11-30",
        "scope": "No antibody MSA; frozen antigen MSAs retained. Isolates design and AF3 validation template effects separately.",
        "artifact_directory": str(artifacts),
        "original_study_directory": str(study),
        "original_design_source_sha256": design_report["source_sha256"],
        "new_validation_source_sha256": next(iter(sources), None),
        "af3_identity": list(next(iter(identities))) if identities else None,
        "missing_cases": missing,
        "new_query_only_prediction_folds": 2 * len(files),
        "reused_template_prediction_folds": 2 * len(files),
        "worker_states": worker_states,
        "design_comparison": design_comparison,
        "validation_comparison": validation,
        "validation_totals_by_design_arm": totals,
        "parent_controls": parents,
        "runs": rows,
        "limitations": [
            "No ground-truth binding data for designed sequences; higher ipTM is not proof of better accuracy",
            "Only two experimental parent frameworks provide structural accuracy controls; PD-L1 parent framework was predicted",
            "AF3-designed rows are same-model reassessment; other eight designers are cross-model AF3 assessment",
            "Three targets and three paired seeds; broad bootstrap intervals limit generalization",
            "Template-assisted predictions reused after native identity checks and identical parent apo/holo replay checks",
        ],
    }


def markdown(report):
    if not report["execution_complete"]:
        raise ValueError("Complete paired validation is required")
    lines = [
        "## 1. Template during design",
        "",
        "No antibody MSA in either design arm. AF3 validation uses the same framework template for both sets. Each cell averages nine winners.",
        "",
        "| Designer | Design without template: AF3 ipTM | Design with template: AF3 ipTM | ipTM >0.7: without → with | ipSAE >0.6: without → with |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["design_comparison"]:
        a, b = row["without_design_template"], row["with_design_template"]
        lines.append(
            f"| {row['model']} | {a['af3_iptm_mean']:.3f} | {b['af3_iptm_mean']:.3f} | {a['af3_iptm_gt_0_7']} → {b['af3_iptm_gt_0_7']} | {a['af3_ipsae_gt_0_6']} → {b['af3_ipsae_gt_0_6']} |"
        )
    lines += [
        "",
        "## 2. Template during AF3 validation",
        "",
        "The same nine template-designed winners per designer are predicted with or without a framework template. No antibody MSA is supplied in either AF3 condition. This changes only the validator input, not the designed sequences.",
        "",
        "| Designer | AF3 single sequence only: ipTM | AF3 with framework template: ipTM | ipTM >0.7: without → with | Framework Cα pLDDT: without → with |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["validation_comparison"]:
        a, b = row["single"], row["template"]
        lines.append(
            f"| {row['designer']} | {a['iptm_mean']:.3f} | {b['iptm_mean']:.3f} | {a['iptm_gt_0_7']} → {b['iptm_gt_0_7']} | {a['framework_ca_plddt_mean_0_100']:.1f} → {b['framework_ca_plddt_mean_0_100']:.1f} |"
        )
    lines += [
        "",
        "## Experimental parent controls",
        "",
        "Cα RMSD compares the antibody framework to its experimental structure after framework superposition. It does not measure the antibody–antigen docking pose.",
        "",
        "| Parent | Apo framework RMSD, Å: single → template | Bound framework RMSD, Å: single → template | Bound ipTM: single → template |",
        "|---|---:|---:|---:|",
    ]
    for row in report["parent_controls"]:
        a, b = row["assessments"]["single"], row["assessments"]["template"]
        if "framework" not in a["apo"]["experimental_ca_rmsd_angstrom"]:
            continue
        lines.append(
            f"| {row['control']} | {a['apo']['experimental_ca_rmsd_angstrom']['framework']:.2f} → {b['apo']['experimental_ca_rmsd_angstrom']['framework']:.2f} | {a['holo']['experimental_ca_rmsd_angstrom']['framework']:.2f} → {b['holo']['experimental_ca_rmsd_angstrom']['framework']:.2f} | {a['metrics']['iptm']:.3f} → {b['metrics']['iptm']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--design-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.markdown and args.markdown.exists():
        parser.error("Output already exists")
    report = collect(
        args.study.resolve(),
        args.artifacts.resolve(),
        json.loads(args.design_report.read_text()),
        args.allow_partial,
    )
    table = markdown(report) if args.markdown else None
    save_report(args.output, report)
    if args.markdown:
        args.markdown.write_text(table)


if __name__ == "__main__":
    main()
