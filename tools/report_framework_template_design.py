"""Paired design-quality comparison under two common AF3 assessment protocols.

Primary: framework MSA without template, matching the previous study.
Secondary: antibody single sequence with the same masked framework template.
Never compare differently conditioned design-model scores as a quality endpoint.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.metrics import interface_pae_scores
from proteinhunters.model_catalog import MODELS
from tools.report_all_designer_msa import (
    CONTEXTS,
    SEEDS,
    paired_statistics,
    read_complete,
    verify_assessment,
    verify_sampling,
)
from tools.validate_gpu import save_report

CONDITIONS = ("msa", "template")
MODES = ("single", "template")


def summarize(rows, condition):
    """Count strict thresholds; missing or nonfinite evidence cannot be a pass."""
    metrics = [row["assessments"][condition]["metrics"] for row in rows]
    if not metrics or any(
        not math.isfinite(m[key])
        for m in metrics
        for key in ("iptm", "ipsae", "binder_plddt", "apo_binder_plddt")
    ):
        raise ValueError("Finite assessment metrics are required")
    return {
        "runs": len(rows),
        "af3_iptm_mean": mean(m["iptm"] for m in metrics),
        "af3_ipsae_mean": mean(m["ipsae"] for m in metrics),
        "af3_iptm_gt_0_7": sum(m["iptm"] > 0.7 for m in metrics),
        "af3_ipsae_gt_0_6": sum(m["ipsae"] > 0.6 for m in metrics),
        "af3_both_thresholds": sum(
            m["iptm"] > 0.7 and m["ipsae"] > 0.6 for m in metrics
        ),
        "af3_numeric_screen_passes": sum(
            row["assessments"][condition]["numeric_screen_passed"] for row in rows
        ),
        "af3_bound_binder_plddt_mean_0_100": 100
        * mean(m["binder_plddt"] for m in metrics),
        "af3_apo_binder_plddt_mean_0_100": 100
        * mean(m["apo_binder_plddt"] for m in metrics),
        "campaign_seconds_mean": mean(row["campaign_seconds"] for row in rows),
        "design_model_iptm_mean": mean(row["design_model_iptm"] for row in rows),
        "generation_accepted_sequences_sum": sum(
            row["generation_accepted_unique_sequences"] for row in rows
        ),
        "generation_exported_run_winners": sum(
            row["generation_winner_exported"] for row in rows
        ),
        "exported_and_af3_numeric_screen_passes": sum(
            row["generation_winner_exported"]
            and row["assessments"][condition]["numeric_screen_passed"]
            for row in rows
        ),
    }


def paired(rows, condition, metric):
    grid = {(r["control"], r["seed"], r["mode"]): r for r in rows}
    pairs = [
        {
            "control": control,
            "seed": seed,
            "single": grid[control, seed, "single"]["assessments"][condition][
                "metrics"
            ][metric],
            "framework": grid[control, seed, "template"]["assessments"][condition][
                "metrics"
            ][metric],
        }
        for control in CONTEXTS
        for seed in SEEDS
    ]
    result = paired_statistics(pairs)
    return {
        key.replace("framework", "template"): value for key, value in result.items()
    }


def verify(row, parent, condition):
    identities = set()
    if condition == "msa":
        identities.update(verify_assessment(row, parent))
    for context in ("holo", "apo"):
        directory = Path(row[context]["structure"]).parent
        job = json.loads((directory / "prediction_input.json").read_text())
        protein = job["sequences"][0]["protein"]
        if protein["sequence"] != row["sequence"]:
            raise ValueError("Assessment query differs from selected sequence")
        if condition == "template" and (
            protein.get("unpairedMsa")
            or protein.get("pairedMsa")
            or protein.get("templates") != [parent["framework_template"]["entry"]]
        ):
            raise ValueError("Template assessor evidence differs between arms")
        if context == "apo":
            if len(job["sequences"]) != 1:
                raise ValueError("Apo prediction retained a target")
        else:
            target = job["sequences"][1]["protein"]
            if (
                target["sequence"] != parent["target"]
                or target["unpairedMsa"] != parent["target_msa"]
                or target.get("templates")
            ):
                raise ValueError("Assessment target evidence differed")
        native = json.loads((directory / "native.json").read_text())
        if native["model"] != "alphafold3" or any(
            native[k] != v
            for k, v in (("seed", 111), ("recycles", 3), ("steps", 200), ("samples", 1))
        ):
            raise ValueError("AF3 assessment protocol differed")
        identities.add((native["binary_sha256"], native["weights_sha256"]))
        if context == "holo":
            summary = json.loads(
                (directory / "model_summary_confidences.json").read_text()
            )
            if summary["iptm"] != row["metrics"]["iptm"]:
                raise ValueError("Reported ipTM differs from retained AF3 summary")
            with np.load(directory / "pae.npz", allow_pickle=False) as data:
                scores = interface_pae_scores(data["pae"], data["token_chain_ids"], "A")
            if any(
                abs(value - row["metrics"][key]) > 1e-12
                for key, value in scores.items()
            ):
                raise ValueError("Reported ipSAE differs from retained PAE")
    return identities


def collect(base, allow_partial=False):
    fixtures = json.loads((base / "fixtures.json").read_text())
    protocol = json.loads((base / "protocol.json").read_text())
    if (
        hashlib.sha256((base / "fixtures.json").read_bytes()).hexdigest()
        != protocol["fixtures_sha256"]
    ):
        raise ValueError("Frozen fixture bytes changed after protocol preparation")
    parents = {case["name"]: case for case in fixtures["controls"]}
    if set(parents) != set(CONTEXTS):
        raise ValueError("Expected all three scaffold contexts")
    sources, identities, mpnn = set(), set(), set()
    parent_controls = {}
    for condition in CONDITIONS:
        report = read_complete(base / "parents" / condition / "report.json")
        sources.add(report["source_sha256"])
        if report["condition"] != condition or len(report["cases"]) != 3:
            raise ValueError("Parent assessment protocol differs")
        parent_controls[condition] = []
        for row in report["cases"]:
            control = row["case"].removesuffix("-parent-control")
            identities.update(verify(row, parents[control], condition))
            parent_controls[condition].append(
                {
                    "control": control,
                    "metrics": row["metrics"],
                    "numeric_screen_passed": row["numeric_screen_passed"],
                }
            )
    records, missing, provenance = [], [], {}
    for model in MODELS:
        if model not in FRAMEWORK_TEMPLATE_MODELS:
            continue
        try:
            design = read_complete(base / model / "design/report.json")
            assessed = {
                c: read_complete(base / model / f"assessment-{c}/report.json")
                for c in CONDITIONS
            }
        except (OSError, ValueError) as error:
            missing.append({"model": model, "error": str(error)})
            continue
        sources.update(r["source_sha256"] for r in (design, *assessed.values()))
        grid = {(r["control"], r["seed"], r["mode"]) for r in design["cases"]}
        if (
            grid != {(c, s, m) for c in CONTEXTS for s in SEEDS for m in MODES}
            or len(design["cases"]) != 18
            or design["cycles"] != 8
            or design["samples"] != 2
            or design["conditioning"] != "template"
        ):
            raise ValueError("Missing design pairs or changed budgets")
        validations = {
            c: {r["case"]: r for r in report["cases"]} for c, report in assessed.items()
        }
        if any(
            len(report["cases"]) != 18
            or report["condition"] != c
            or set(validations[c]) != {r["case"] for r in design["cases"]}
            for c, report in assessed.items()
        ):
            raise ValueError("Missing assessment pairs or changed condition")
        for winner in design["cases"]:
            parent = parents[winner["control"]]
            if (
                winner["candidates"] != 16
                or not winner["all_sequence_and_alignment_invariants_passed"]
            ):
                raise ValueError("Generation invariant checks failed")
            folder = Path(winner["folder"])
            configuration = json.loads((folder / "configuration.json").read_text())
            if (
                configuration["framework_msa"]
                or configuration["exact"]
                or bool(configuration["framework_template"])
                != (winner["mode"] == "template")
            ):
                raise ValueError("Unmatched design conditioning/precision")
            mpnn.update(verify_sampling(winner, parent))
            initial = next(folder.glob("campaign/**/initial/native/native.json"))
            native = json.loads(initial.read_text())
            identity = {
                k: native[k]
                for k in (
                    "binary_sha256",
                    "weights_sha256",
                    "weights_source",
                    "weight_files_sha256",
                    "dependencies",
                )
                if k in native
            }
            if (
                native["model"] != model
                or model in provenance
                and provenance[model] != identity
            ):
                raise ValueError("Designer identity changed")
            provenance[model] = identity
            summary = json.loads((folder / "summary.json").read_text())
            exported = {
                json.loads((Path(path) / "prediction_input.json").read_text())[
                    "sequences"
                ][0]["protein"]["sequence"]
                for path in summary["exports"]
            }
            assessment_rows = {}
            for condition in CONDITIONS:
                row = validations[condition][winner["case"]]
                if row["sequence"] != winner["best_sequence"]:
                    raise ValueError("Assessment changed the preselected winner")
                identities.update(verify(row, parent, condition))
                assessment_rows[condition] = {
                    "metrics": row["metrics"],
                    "numeric_screen_passed": row["numeric_screen_passed"],
                    "regions": {
                        context: row[context]["regions"] for context in ("holo", "apo")
                    },
                }
            records.append(
                {
                    "case": winner["case"],
                    "model": model,
                    "control": winner["control"],
                    "seed": winner["seed"],
                    "mode": winner["mode"],
                    "sequence": winner["best_sequence"],
                    "design_model_iptm": winner["best_iptm"],
                    "campaign_seconds": winner["seconds"],
                    "target_components_sha256": winner["target_components_sha256"],
                    "generation_accepted_unique_sequences": winner[
                        "accepted_unique_sequences"
                    ],
                    "generation_winner_exported": winner["best_sequence"] in exported,
                    "assessments": assessment_rows,
                }
            )
    if missing and not allow_partial:
        raise ValueError(
            "Designers incomplete: " + ", ".join(r["model"] for r in missing)
        )
    if (
        sources != {protocol["source_sha256"]}
        or len(identities) != 1
        or records
        and len(mpnn) != 1
    ):
        raise ValueError("Package, AF3 or ABMPNN identities differ")
    for control in CONTEXTS:
        if (
            records
            and len(
                {
                    r["target_components_sha256"]
                    for r in records
                    if r["control"] == control
                }
            )
            != 1
        ):
            raise ValueError("Target design evidence differs across arms")
    summary = []
    for model in MODELS:
        rows = [r for r in records if r["model"] == model]
        if not rows:
            continue
        entry = {"model": model, "assessments": {}}
        for condition in CONDITIONS:
            entry["assessments"][condition] = {
                "arms": {
                    m: summarize([r for r in rows if r["mode"] == m], condition)
                    for m in MODES
                },
                "paired_iptm": paired(rows, condition, "iptm"),
                "paired_ipsae": paired(rows, condition, "ipsae"),
                "by_context": {
                    c: {
                        m: summarize(
                            [r for r in rows if r["control"] == c and r["mode"] == m],
                            condition,
                        )
                        for m in MODES
                    }
                    for c in CONTEXTS
                },
            }
        summary.append(entry)
    binary, weights = identities.pop()
    return {
        "date": "2026-11-30",
        "execution_complete": not missing,
        "source_sha256": sources.pop(),
        "protocol": protocol,
        "artifact_directory": str(base),
        "missing_models": missing,
        "unsupported_models": [
            {"model": m, "reason": "Native trunk does not consume structural templates"}
            for m in MODELS
            if m not in FRAMEWORK_TEMPLATE_MODELS
        ],
        "campaigns": len(records),
        "candidate_assessments": 16 * len(records),
        "winner_validation_folds": 4 * len(records),
        "parent_validation_folds": 12,
        "af3_binary_sha256": binary,
        "af3_weights_sha256": weights,
        "abmpnn_checkpoint_sha256": next(iter(mpnn), None),
        "designer_provenance": provenance,
        "frozen_inputs": {
            "scope": fixtures["scope"],
            "controls": [
                {
                    **{
                        k: parents[c][k]
                        for k in (
                            "name",
                            "sequence",
                            "target",
                            "annotation",
                            "target_msa",
                        )
                    },
                    "alignments": {"framework": parents[c]["alignments"]["framework"]},
                    "reference": None,
                    "framework_template": {
                        k: parents[c]["framework_template"][k]
                        for k in ("entry", "info", "origin")
                    },
                }
                for c in CONTEXTS
            ],
        },
        "parent_controls": parent_controls,
        "summary": summary,
        "totals": {
            condition: {
                m: summarize([r for r in records if r["mode"] == m], condition)
                for m in MODES
            }
            for condition in CONDITIONS
        }
        if records
        else {},
        "runs": records,
        "limitations": [
            "AF3 designer has same-model reassessment; eight other compatible designers have cross-model AF3 assessment",
            "Only three contexts and three paired seeds; hierarchical intervals do not establish generalization",
            "5JYL native parent has low AF3 docking confidence under both assessment protocols",
            "PD-L1 framework template was predicted for the unchanged parent using AF3/framework MSA; other two were experimental",
            "Template-conditioned confidence and threshold passes do not demonstrate binding; all generation acceptance labels remain unchanged",
        ],
    }


def markdown(report):
    if not report["execution_complete"]:
        raise ValueError("A complete comparison is required for publication")
    lines = [
        "## Results",
        "",
        f"All **{report['campaigns']} campaigns** completed, with **{report['candidate_assessments']:,} candidate assessments**, **{report['winner_validation_folds']} AF3 winner-validation folds** and **12 parent-control folds**.",
        "",
    ]
    for condition, title in (
        ("msa", "Primary: AF3 framework MSA, no template"),
        ("template", "Secondary: AF3 antibody single sequence with common framework template"),
    ):
        directions = [
            r["assessments"][condition]["paired_iptm"]["mean_direction"]
            for r in report["summary"]
        ]
        totals = report["totals"][condition]
        a, b = totals["single"], totals["template"]
        lines += [
            f"### {title}",
            "",
            f"Mean ipTM is higher for **{directions.count('higher')}** designers, lower for **{directions.count('lower')}**, and unchanged for **{directions.count('unchanged')}**. These are descriptive directions on this panel.",
            "",
            f"Across the {a['runs']} winners per arm: ipTM >0.7 **{a['af3_iptm_gt_0_7']} → {b['af3_iptm_gt_0_7']}**; ipSAE >0.6 **{a['af3_ipsae_gt_0_6']} → {b['af3_ipsae_gt_0_6']}**; full numerical AF3 screens **{a['af3_numeric_screen_passes']} → {b['af3_numeric_screen_passes']}**.",
            "",
            "| Designer | AF3 ipTM: no template → template | Paired change [95% interval] | ipTM >0.7 | ipSAE >0.6 | Bound binder pLDDT, 0–100 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in report["summary"]:
            r = row["assessments"][condition]
            a, b = r["arms"]["single"], r["arms"]["template"]
            stats = r["paired_iptm"]
            lo, hi = stats["hierarchical_bootstrap_95_interval"]
            lines.append(
                f"| {row['model']} | {a['af3_iptm_mean']:.3f} → {b['af3_iptm_mean']:.3f} | {stats['template_minus_single_mean']:+.3f} [{lo:+.4f}, {hi:+.4f}] | {a['af3_iptm_gt_0_7']}/9 → {b['af3_iptm_gt_0_7']}/9 | {a['af3_ipsae_gt_0_6']}/9 → {b['af3_ipsae_gt_0_6']}/9 | {a['af3_bound_binder_plddt_mean_0_100']:.1f} → {b['af3_bound_binder_plddt_mean_0_100']:.1f} |"
            )
        lines += [""]
    lines += [
        "### Primary target-specific changes",
        "",
        "Mean AF3 ipTM change (template design minus no-template design), three paired seeds per cell.",
        "",
        "| Designer | VHH / PD-L1 | 1RI8 VHH / lysozyme | 5JYL scFv / P-cadherin |",
        "|---|---:|---:|---:|",
    ]
    for row in report["summary"]:
        values = [
            row["assessments"]["msa"]["by_context"][c]["template"]["af3_iptm_mean"]
            - row["assessments"]["msa"]["by_context"][c]["single"]["af3_iptm_mean"]
            for c in CONTEXTS
        ]
        lines.append(
            "| " + row["model"] + " | " + " | ".join(f"{v:+.3f}" for v in values) + " |"
        )
    lines += [
        "",
        "### Generation acceptance and observed runtime",
        "",
        "Accepted counts sum unique exports within each campaign; a sequence repeated across campaigns can be counted more than once. Run-winner counts refer to the preselected winners assessed above. All original acceptance labels are retained. Runtime includes startup and cache reuse.",
        "",
        "| Designer | Generation accepted sequences: no template → template | Exported run winners | Exported winners passing primary AF3 screen | Mean campaign seconds | Runtime ratio: template / no template |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["summary"]:
        arms = row["assessments"]["msa"]["arms"]
        a, b = arms["single"], arms["template"]
        lines.append(
            f"| {row['model']} | {a['generation_accepted_sequences_sum']} → {b['generation_accepted_sequences_sum']} | {a['generation_exported_run_winners']}/9 → {b['generation_exported_run_winners']}/9 | {a['exported_and_af3_numeric_screen_passes']}/9 → {b['exported_and_af3_numeric_screen_passes']}/9 | {a['campaign_seconds_mean']:.1f} → {b['campaign_seconds_mean']:.1f} | {b['campaign_seconds_mean'] / a['campaign_seconds_mean']:.2f}× |"
        )
    lines += [""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.markdown and args.markdown.exists():
        parser.error("Output already exists")
    report = collect(args.artifacts.resolve(), args.allow_partial)
    table = markdown(report) if args.markdown else None
    save_report(args.output, report)
    if args.markdown:
        args.markdown.write_text(table)


if __name__ == "__main__":
    main()
