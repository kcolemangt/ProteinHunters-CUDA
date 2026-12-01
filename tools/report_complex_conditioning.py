"""Collect matched design/validator recipe comparisons without equating confidence to accuracy."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.metrics import interface_pae_scores
from proteinhunters.model_catalog import MODELS
from tools.benchmark_complex_conditioning import (
    ARMS,
    SEEDS,
    VALIDATION_ARMS,
    conditioned_job,
    read,
    save,
    template_spec,
)


def statistics(rows):
    if not rows:
        return None
    return {
        "n": len(rows),
        **{
            key + "_mean": float(np.mean([r[key] for r in rows]))
            for key in ("iptm", "ipsae", "binder_plddt", "pose_rmsd_to_fixed_prior")
        },
        "iptm_gt_0_7": sum(r["iptm"] > 0.7 for r in rows),
        "ipsae_gt_0_6": sum(r["ipsae"] > 0.6 for r in rows),
    }


def paired_delta(baseline, alternative, *, clustered=False):
    """Resample matched case/seed units; generation-arm repeats stay together."""
    shared = sorted(baseline.keys() & alternative.keys())
    if not shared:
        return None
    clusters = defaultdict(list)
    for key in shared:
        cluster = key[:2] if clustered else key
        clusters[cluster].append(alternative[key]["iptm"] - baseline[key]["iptm"])
    values = np.asarray([np.mean(v) for v in clusters.values()])
    rng = np.random.default_rng(111)
    draws = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return {
        "pairs": len(shared),
        "resampling_units": len(values),
        "iptm_delta": float(values.mean()),
        "bootstrap_95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def verify_fold(row):
    path = Path(row["structure"]).parent
    with np.load(path / "pae.npz") as arrays:
        metrics = interface_pae_scores(
            arrays["pae"], arrays["token_chain_ids"].tolist(), "A"
        )
    if not np.isclose(metrics["ipsae"], row["metrics"]["ipsae"], atol=1e-12, rtol=0):
        raise ValueError("Retained PAE disagrees with reported ipSAE")
    native = read(path / "native.json")
    summary = read(path / "model_summary_confidences.json")
    if not np.isclose(summary["iptm"], row["metrics"]["iptm"], atol=1e-12, rtol=0):
        raise ValueError("Retained native ipTM disagrees with report")
    if (
        native["status"] != "completed"
        or native["seed"] != 111
        or native["recycles"] != 3
        or native["steps"] != 200
        or native["samples"] != 1
    ):
        raise ValueError("Changed validation inference budget")
    return {k: native[k] for k in ("model", "binary_sha256", "weights_sha256")}


def collect(base, fixtures, partial=False):
    cases = {c["name"]: c for c in fixtures["cases"]}
    expected_generation = sum(
        sum(
            len(SEEDS)
            * (
                len(ARMS) + (c["category"] == "antibody")
                if m in FRAMEWORK_TEMPLATE_MODELS
                else 1
            )
            for c in cases.values()
        )
        for m in MODELS
    )
    generation = [read(p) for p in (base / "generation").glob("*/*.json")]
    common = [read(p) for p in (base / "common-assessment").glob("*/*.json")]
    validation = [read(p) for p in (base / "validation").glob("*/*.json")]
    controls = [read(p) for p in (base / "pose-controls").glob("*/*.json")]
    panel_size = sum(
        len(SEEDS) * (len(ARMS) + (c["category"] == "antibody")) for c in cases.values()
    )
    expected_validation = sum(
        sum(
            len(SEEDS)
            * (len(ARMS) + (c["category"] == "antibody"))
            * (
                len(VALIDATION_ARMS) + (c["category"] == "antibody")
                if m in FRAMEWORK_TEMPLATE_MODELS
                else 2
            )
            for c in cases.values()
        )
        for m in MODELS
    )
    expected_controls = len(FRAMEWORK_TEMPLATE_MODELS) * len(cases) * 3
    observed = {
        "generation": len(generation),
        "common_assessment": len(common),
        "validation": len(validation),
        "pose_controls": len(controls),
    }
    expected = {
        "generation": expected_generation,
        "common_assessment": expected_generation,
        "validation": expected_validation,
        "pose_controls": expected_controls,
    }
    failures = {
        stage: [r for r in rows if not r.get("complete")]
        for stage, rows in [
            ("generation", generation),
            ("common_assessment", common),
            ("validation", validation),
            ("pose_controls", controls),
        ]
    }
    complete = observed == expected and not any(failures.values())
    if not partial and not complete:
        raise ValueError(
            f"Incomplete experiment: {observed}, expected {expected}; failures {[len(v) for v in failures.values()]}"
        )
    identities = defaultdict(set)
    for row in common + validation:
        if row.get("complete"):
            source = row["source"]
            case = cases[source["case"]]
            common_condition = row in common
            condition = "target_msa" if common_condition else row["condition"]
            expected_input = conditioned_job(case, condition, source["sequence"])
            if case["category"] == "antibody" and (
                common_condition or condition == "framework_template_msa"
            ):
                expected_input["sequences"][0]["protein"]["templates"] = [
                    case["framework_entry"]
                ]
            directory = Path(row["structure"]).parent
            if read(directory / "prediction_input.json") != expected_input:
                raise ValueError("Validation sequence or conditioning evidence changed")
            expected_template = (
                None
                if common_condition
                else template_spec(case, condition, source["structure"])
            )
            native = read(directory / "native.json")
            if expected_template is None:
                if native.get("structural_template"):
                    raise ValueError(
                        "Unexpected full-complex prior in the common or template-free assessor"
                    )
            elif (
                native.get("structural_template", {}).get("source_mmcif_sha256")
                != hashlib.sha256(expected_template["mmcif"].encode()).hexdigest()
            ):
                raise ValueError(
                    "Validation complex template differs from the selected source"
                )
            identity = verify_fold(row)
            identities[identity["model"]].add(
                (identity["binary_sha256"], identity["weights_sha256"])
            )
    if any(len(v) != 1 for v in identities.values()):
        raise ValueError("Model binary/checkpoint identity changed during assessment")
    by_design = defaultdict(dict)
    for row in common:
        if row.get("complete"):
            src = row["source"]
            by_design[src["model"], src["category"], src["arm"]][
                src["case"], src["seed"]
            ] = row["metrics"]
    design_rows = []
    for model in MODELS:
        for category in ("protein", "antibody"):
            available = {
                arm: by_design[model, category, arm]
                for arm in (*ARMS, "framework_template_msa")
                if by_design[model, category, arm]
            }
            if not available:
                continue
            baseline = available.get("target_msa", {})
            design_rows.append(
                {
                    "designer": model,
                    "category": category,
                    "common_af3": {
                        arm: statistics(list(values.values()))
                        for arm, values in available.items()
                    },
                    "paired_against_target_msa": {
                        arm: paired_delta(baseline, values)
                        for arm, values in available.items()
                        if arm != "target_msa"
                    },
                    "complex_vs_framework": paired_delta(
                        available.get("framework_template_msa", {}),
                        available.get("complex_template_single", {}),
                    )
                    if category == "antibody"
                    else None,
                }
            )
    by_validator = defaultdict(dict)
    for row in validation:
        if row.get("complete"):
            src = row["source"]
            by_validator[row["validator"], row["category"], row["condition"]][
                src["case"], src["seed"], src["arm"]
            ] = row["metrics"]
    validator_rows = []
    for model in MODELS:
        for category in ("protein", "antibody"):
            available = {
                arm: by_validator[model, category, arm]
                for arm in (*VALIDATION_ARMS, "framework_template_msa")
                if by_validator[model, category, arm]
            }
            if not available:
                continue
            validator_rows.append(
                {
                    "validator": model,
                    "category": category,
                    "conditions": {
                        arm: statistics(list(values.values()))
                        for arm, values in available.items()
                    },
                    "paired_against_target_msa": {
                        arm: paired_delta(
                            available.get("target_msa", {}), values, clustered=True
                        )
                        for arm, values in available.items()
                        if arm != "target_msa"
                    },
                    "complex_vs_all_single": paired_delta(
                        available.get("all_single", {}),
                        available.get("design_complex_single", {}),
                        clustered=True,
                    ),
                    "complex_vs_framework": paired_delta(
                        available.get("framework_template_msa", {}),
                        available.get("design_complex_single", {}),
                        clustered=True,
                    )
                    if category == "antibody"
                    else None,
                }
            )
    compact = []
    for stage, rows in [("common_assessment", common), ("validation", validation)]:
        for row in rows:
            if row.get("complete"):
                src = row["source"]
                compact.append(
                    {
                        "stage": stage,
                        "designer": src["model"],
                        "validator": row["validator"],
                        "case": src["case"],
                        "seed": src["seed"],
                        "generation_arm": src["arm"],
                        "condition": row["condition"],
                        "sequence_sha256": hashlib.sha256(
                            src["sequence"].encode()
                        ).hexdigest(),
                        "metrics": row["metrics"],
                    }
                )
    audit = read(base / "feature-audit-reproduced/report.json")
    if not audit["all_complete"]:
        raise ValueError("Cross-chain geometry audit did not pass")
    return {
        "execution_complete": complete,
        "scope": fixtures["scope"],
        "artifact_directory": str(base),
        "expected": expected,
        "observed": observed,
        "failures": failures,
        "shared_validation_panel_size": panel_size,
        "generation_candidates_per_campaign": 8,
        "generation_seeds": list(SEEDS),
        "validation_seed": 111,
        "model_identities": {
            m: [list(i) for i in ids] for m, ids in identities.items()
        },
        "feature_audit": audit,
        "design_comparison": design_rows,
        "validation_comparison": validator_rows,
        "pose_controls": controls,
        "generation_runs": generation,
        "assessed_runs": compact,
        "limitations": [
            "One de novo protein target and two antibody contexts; bootstrap intervals describe seeds in this panel, not unseen-target generalization.",
            "Only AF3 provides the common assessor for all designer outputs; AF3-designed rows are same-model reassessment.",
            "All validators share Boltz2-selected winners; this is not the full designer-by-validator Cartesian product.",
            "Target-template and complex-template single-sequence recipes remove target MSA as well; all-single validation controls isolate the added template from MSA removal.",
            "Reference complexes are predicted priors, not experimental complex truth. Pose RMSD is agreement with the prior, not binding accuracy.",
            "A template built from the candidate design can favor its own pose; confidence increases alone cannot establish a better validator.",
            "ESMFold2 variants support MSA/single-sequence arms but not structural templates.",
            "Four design cycles, two MPNN samples per cycle; hypotheses require a broader benchmark and experimental testing.",
        ],
    }


def markdown(report):
    lines = [
        "# Complex-template conditioning pilot",
        "",
        "No binder MSA is supplied. Template-only arms also remove target MSA. Scores are mean ipTM; higher confidence is not necessarily higher accuracy.",
        "",
        "## Generation: common AF3 assessment",
        "",
        "AF3 uses fixed target MSA for all generation arms, plus a masked framework template for antibodies. Full complex priors are withheld from this common assessor.",
        "",
        "| Designer | Type | Target MSA | Target template, single | Complex template, single | Framework + target MSA |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in report["design_comparison"]:
        scores = row["common_af3"]
        values = [
            f"{scores[arm]['iptm_mean']:.3f}" if arm in scores else "unsupported"
            for arm in (*ARMS, "framework_template_msa")
        ]
        if row["category"] == "protein":
            values[-1] = "—"
        lines.append(
            "| " + " | ".join([row["designer"], row["category"], *values]) + " |"
        )
    lines += [
        "",
        "## Validation: same sequences in each condition",
        "",
        "Shared Boltz2 winner panel; three seeds, all generation arms. Protein n=9, antibody n=24 per condition. All-single means neither chain has an MSA.",
        "",
        "| Validator | Type | Target MSA | All single | Target template | Fixed complex | Design complex | Framework + target MSA |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["validation_comparison"]:
        scores = row["conditions"]
        values = [
            f"{scores[arm]['iptm_mean']:.3f}" if arm in scores else "unsupported"
            for arm in (*VALIDATION_ARMS, "framework_template_msa")
        ]
        if row["category"] == "protein":
            values[-1] = "—"
        lines.append(
            "| " + " | ".join([row["validator"], row["category"], *values]) + " |"
        )
    lines += [
        "",
        "## Deliberately displaced pose controls",
        "",
        "A 50 Å target translation changes the prior pose without changing either chain fold. References are predicted; this control tests sensitivity and possible confidence inflation.",
        "",
        "| Model | Context | Input | ipTM | Binder pose RMSD to original prior, Å |",
        "|---|---|---|---:|---:|",
    ]
    for row in report["pose_controls"]:
        if row.get("complete"):
            metrics = row["metrics"]
            lines.append(
                f"| {row['model']} | {row['case']} | {row['condition']} | {metrics['iptm']:.3f} | {metrics['pose_rmsd_to_original_reference']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or (args.markdown and args.markdown.exists()):
        parser.error("Refusing to overwrite a report")
    report = collect(args.artifacts, read(args.fixtures), args.allow_partial)
    save(args.output, report)
    if args.markdown:
        args.markdown.write_text(markdown(report))
    print(
        json.dumps(
            {
                "execution_complete": report["execution_complete"],
                "observed": report["observed"],
                "expected": report["expected"],
            }
        )
    )


if __name__ == "__main__":
    main()
