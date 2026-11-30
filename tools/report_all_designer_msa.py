"""Compare all designers using paired AF3 validation of identical-budget runs.

The primary endpoint is AF3 ipTM of each design-model-selected run winner.
Framework and no-binder-MSA arms receive identical AF3 assessment information.
Bootstrap intervals resample scaffold contexts, then matched seed pairs within
each context. They describe this small computational panel, not general affinity.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from proteinhunters.framework_msa import aligned_records
from proteinhunters.model_catalog import MODELS
from tools.validate_gpu import save_report

CONTEXTS = ("example-pdl1", "1ri8", "5jyl")
SEEDS = (7, 11, 53)


def paired_statistics(pairs):
    """Summarize complete context/seed pairs; never discard a missing arm."""
    grid = {(row["control"], row["seed"]): row for row in pairs}
    expected = {(context, seed) for context in CONTEXTS for seed in SEEDS}
    if set(grid) != expected or len(pairs) != len(expected):
        raise ValueError("Complete, unique scaffold/seed pairs are required")
    differences = np.array(
        [
            [
                grid[context, seed]["framework"] - grid[context, seed]["single"]
                for seed in SEEDS
            ]
            for context in CONTEXTS
        ],
        dtype=float,
    )
    if not np.isfinite(differences).all():
        raise ValueError("Finite paired validation metrics are required")
    rng = np.random.default_rng(111)
    contexts = rng.integers(0, len(CONTEXTS), size=(10000, len(CONTEXTS)))
    seeds = rng.integers(0, len(SEEDS), size=(10000, len(CONTEXTS), len(SEEDS)))
    samples = differences[contexts[:, :, None], seeds].mean(axis=(1, 2))
    delta = float(differences.mean())
    return {
        "pairs": len(pairs),
        "contexts": len(CONTEXTS),
        "framework_minus_single_mean": delta,
        "hierarchical_bootstrap_95_interval": np.quantile(
            samples, [0.025, 0.975]
        ).tolist(),
        "framework_higher_pairs": int((differences > 1e-6).sum()),
        "framework_lower_pairs": int((differences < -1e-6).sum()),
        "tied_pairs": int((np.abs(differences) <= 1e-6).sum()),
        "positive_context_means": int((differences.mean(axis=1) > 1e-6).sum()),
        "mean_direction": "higher"
        if delta > 1e-6
        else "lower"
        if delta < -1e-6
        else "unchanged",
    }


def read_complete(path):
    report = json.loads(path.read_text())
    if not report["all_complete"] or not report.get("source_unchanged", False):
        raise ValueError("Incomplete/source-modified experiment: " + str(path))
    return report


def markdown_results(report):
    if not report["execution_complete"]:
        raise ValueError("A complete study is required for the published results table")
    directions = [row["paired_af3_iptm"]["mean_direction"] for row in report["summary"]]
    lines = [
        "## Results",
        "",
        f"All **{report['completed_design_campaigns']} campaigns** completed, with "
        f"**{report['candidate_assessments']:,} candidate assessments** and "
        f"**{report['winner_af3_predictions']} winner-validation folds**. "
        "The last count excludes the previously assessed unchanged parent controls.",
        "",
        f"Mean AF3 ipTM is higher with framework MSA for **{directions.count('higher')}** designers, "
        f"lower for **{directions.count('lower')}**, and unchanged for **{directions.count('unchanged')}**. "
        "These describe score directions on this panel, not statistically established or universal improvements.",
        "",
        "Each arm contains nine run winners. Binder pLDDT is atom-weighted, measured in the complex, on a 0–100 scale. "
        "Intervals refer to the paired AF3 ipTM change; screens use all numerical gates, not ipTM alone.",
        "",
        "| Designer | AF3 ipTM: no MSA → framework | Paired change [95% interval] | AF3 binder pLDDT: no MSA → framework | AF3 screens: no MSA → framework |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["summary"]:
        low, high = row["arms"]["single"], row["arms"]["framework"]
        stats = row["paired_af3_iptm"]
        a, b = stats["hierarchical_bootstrap_95_interval"]
        model = row["model"] + (
            " (same-model check)" if row["model"] == "alphafold3" else ""
        )
        lines.append(
            f"| {model} | {low['af3_iptm_mean']:.3f} → {high['af3_iptm_mean']:.3f} | "
            f"{stats['framework_minus_single_mean']:+.3f} [{a:+.3f}, {b:+.3f}] | "
            f"{low['af3_holo_binder_plddt_mean_0_100']:.1f} → {high['af3_holo_binder_plddt_mean_0_100']:.1f} | "
            f"{low['af3_screen_passes']}/9 → {high['af3_screen_passes']}/9 |"
        )
    lines += [
        "",
        "### Target-specific changes",
        "",
        "Paired mean AF3 ipTM change (framework minus no binder MSA). Each cell uses three matched seeds.",
        "",
        "| Designer | Example VHH / PD-L1 | 1RI8 VHH / lysozyme | 5JYL scFv / P-cadherin |",
        "|---|---:|---:|---:|",
    ]
    for row in report["summary"]:
        values = [
            row["by_context"][c]["framework"]["af3_iptm_mean"]
            - row["by_context"][c]["single"]["af3_iptm_mean"]
            for c in CONTEXTS
        ]
        lines.append(
            "| " + row["model"] + " | " + " | ".join(f"{v:+.3f}" for v in values) + " |"
        )
    return "\n".join(lines) + "\n"


def verify_assessment(row, parent):
    """Check actual native inputs and assessor identity, not just reported labels."""
    expected_rows = aligned_records(
        parent["alignments"]["framework"], parent["sequence"]
    )[1:]
    identities = []
    for context in ("holo", "apo"):
        directory = Path(row[context]["structure"]).parent
        job = json.loads((directory / "prediction_input.json").read_text())
        protein = job["sequences"][0]["protein"]
        if protein["sequence"] != row["sequence"] or protein.get("templates"):
            raise ValueError("Assessment query/template mismatch")
        if (
            aligned_records(protein["unpairedMsa"], protein["sequence"])[1:]
            != expected_rows
        ):
            raise ValueError("Assessment supplied different framework evidence")
        if context == "holo":
            target = job["sequences"][1]["protein"]
            if (
                target["sequence"] != parent["target"]
                or target["unpairedMsa"] != parent["target_msa"]
                or target.get("templates")
            ):
                raise ValueError("Assessment supplied different target information")
        elif len(job["sequences"]) != 1:
            raise ValueError("Apo assessment retained a target")
        native = json.loads((directory / "native.json").read_text())
        if native["model"] != "alphafold3" or any(
            native[key] != value
            for key, value in (
                ("seed", 111),
                ("recycles", 3),
                ("steps", 200),
                ("samples", 1),
            )
        ):
            raise ValueError("AF3 assessment protocol differed")
        identities.append((native["binary_sha256"], native["weights_sha256"]))
    return identities


def verify_sampling(winner, parent):
    """Require the same native proposer, masks and sampling budget in every run."""
    files = sorted(Path(winner["folder"]).glob("campaign/**/mpnn/redesign.json"))
    if len(files) != 8 or [p.parent.parent.name for p in files] != [
        f"cycle-{i:03d}" for i in range(1, 9)
    ]:
        raise ValueError("Expected eight retained ABMPNN calls per campaign")
    cdrs = set(parent["annotation"]["regions"]["cdr"])
    fixed = set(range(len(parent["sequence"]))) - cdrs
    hashes = set()
    for cycle, path in enumerate(files):
        record = json.loads(path.read_text())
        request = record["native_request"]
        if (
            record["status"] != "completed"
            or record["model_type"] != "abmpnn"
            or request["samples"] != 2
            or request["seed"] != 111 + 1000 * winner["seed"]
            or request["temperature"] != 0.1
            or request["omit"] != ("C,P" if cycle == 0 else "C")
            or request["bias"] != ""
            or set(request["fixed"]) != fixed
        ):
            raise ValueError("ABMPNN sampling or protected mask differed")
        hashes.add(request["blob_sha256"])
    return hashes


def collect(base, previous=None, *, allow_partial=False):
    fixtures = json.loads((base / "fixtures.json").read_text())
    parents = {case["name"]: case for case in fixtures["controls"]}
    if set(parents) != set(CONTEXTS):
        raise ValueError("Expected the same three scaffold/target contexts")
    records, missing, sources, identities = [], [], set(), set()
    reused = []
    designer_provenance = {}
    mpnn_hashes = set()
    for model in MODELS:
        if (
            model in {"alphafold3", "boltz2"}
            and previous is not None
            and not (base / model / "design/report.json").exists()
        ):
            reused.append(model)
            suffix = "af3" if model == "alphafold3" else "boltz2"
            campaign_paths = [
                previous / f"design-{suffix}/report.json",
                previous / f"design-scfv-{suffix}/report.json",
            ]
            assessment_paths = [
                previous / "assessment-af3/report.json",
                previous / "assessment-scfv-af3/report.json",
            ]
        else:
            campaign_paths = [base / model / "design/report.json"]
            assessment_paths = [base / model / "assessment/report.json"]
        try:
            campaigns = [read_complete(path) for path in campaign_paths]
            assessments = [read_complete(path) for path in assessment_paths]
        except (OSError, ValueError) as error:
            missing.append({"model": model, "error": str(error)})
            continue
        sources.update(report["source_sha256"] for report in campaigns + assessments)
        winners = [row for report in campaigns for row in report["cases"]]
        validated = {
            row["case"]: row
            for report in assessments
            for row in report["cases"]
            if row["design"] and row["design"]["model"] == model
        }
        expected = {
            (c, s, m) for c in CONTEXTS for s in SEEDS for m in ("single", "framework")
        }
        keys = {(r["control"], r["seed"], r["mode"]) for r in winners}
        if (
            len(winners) != 18
            or keys != expected
            or set(validated) != {r["case"] for r in winners}
        ):
            raise ValueError("Missing or duplicate design/assessment pairs: " + model)
        if any(report["cycles"] != 8 or report["samples"] != 2 for report in campaigns):
            raise ValueError("Design budgets differ")
        for winner in winners:
            if (
                winner["candidates"] != 16
                or not winner["all_sequence_and_alignment_invariants_passed"]
            ):
                raise ValueError("Design budget or sequence/alignment checks differed")
            if ("--exact" in winner["command"]) != (model == "esmfold2"):
                raise ValueError(
                    "Designer precision differed from the matched protocol"
                )
            row = validated[winner["case"]]
            if row["sequence"] != winner["best_sequence"]:
                raise ValueError("Validation changed the selected run winner")
            identities.update(verify_assessment(row, parents[winner["control"]]))
            mpnn_hashes.update(verify_sampling(winner, parents[winner["control"]]))
            initial = next(
                Path(winner["folder"]).glob("campaign/**/initial/native/native.json")
            )
            native = json.loads(initial.read_text())
            # Precision is a server startup option, absent from the per-request
            # argv retained in native.json. Check the saved generator settings
            # as well as its command above; NativeSession uses these settings.
            configuration = json.loads(
                (Path(winner["folder"]) / "configuration.json").read_text()
            )
            if (
                native["model"] != model
                or configuration["model"] != model
                or configuration["exact"] != (model == "esmfold2")
            ):
                raise ValueError(
                    "Native designer model/precision differed from the declared protocol"
                )
            identity = {
                key: native[key]
                for key in (
                    "binary_sha256",
                    "weights_sha256",
                    "weights_source",
                    "weight_files_sha256",
                    "dependencies",
                )
                if key in native
            }
            if model in designer_provenance and designer_provenance[model] != identity:
                raise ValueError(
                    "Designer checkpoint/binary changed between paired runs"
                )
            designer_provenance[model] = identity
            generation = json.loads(
                (Path(winner["folder"]) / "summary.json").read_text()
            )
            exported_sequences = {
                json.loads((Path(path) / "prediction_input.json").read_text())[
                    "sequences"
                ][0]["protein"]["sequence"]
                for path in generation["exports"]
            }
            records.append(
                {
                    "case": winner["case"],
                    "model": model,
                    "control": winner["control"],
                    "mode": winner["mode"],
                    "seed": winner["seed"],
                    "sequence": row["sequence"],
                    "design_best_iptm": winner["best_iptm"],
                    "design_best_complex_plddt": winner["best_plddt"],
                    "design_accepted_unique_sequences": winner[
                        "accepted_unique_sequences"
                    ],
                    "design_winner_exported": row["sequence"] in exported_sequences,
                    "target_components_sha256": winner["target_components_sha256"],
                    "af3": row["metrics"],
                    "af3_numeric_screen_passed": row["numeric_screen_passed"],
                    "af3_regions": {
                        context: row[context]["regions"] for context in ("apo", "holo")
                    },
                    "design_precision": "exact" if model == "esmfold2" else "fast",
                    "af3_is_same_model_reassessment": model == "alphafold3",
                }
            )
    if missing and not allow_partial:
        raise ValueError(
            "Designers not complete: " + ", ".join(row["model"] for row in missing)
        )
    if len(sources) != 1 or len(identities) != 1 or len(mpnn_hashes) != 1:
        raise ValueError("Package source, AF3 identity or ABMPNN checkpoint differed")
    for control in CONTEXTS:
        if (
            len(
                {
                    row["target_components_sha256"]
                    for row in records
                    if row["control"] == control
                }
            )
            != 1
        ):
            raise ValueError("Target input differed across design conditions/models")
    summary = []
    for model in MODELS:
        selected = [row for row in records if row["model"] == model]
        if not selected:
            continue
        by_key = {(row["control"], row["seed"], row["mode"]): row for row in selected}
        pairs = []
        for control in CONTEXTS:
            for seed in SEEDS:
                pairs.append(
                    {
                        "control": control,
                        "seed": seed,
                        **{
                            mode: by_key[control, seed, mode]["af3"]["iptm"]
                            for mode in ("single", "framework")
                        },
                    }
                )
        entry = {
            "model": model,
            "paired_af3_iptm": paired_statistics(pairs),
            "arms": {},
            "by_context": {},
        }
        for control in (None, *CONTEXTS):
            arms = {}
            for mode in ("single", "framework"):
                rows = [
                    r
                    for r in selected
                    if r["mode"] == mode
                    and (control is None or r["control"] == control)
                ]
                arms[mode] = {
                    "runs": len(rows),
                    "unique_winner_sequences": len({r["sequence"] for r in rows}),
                    "design_best_iptm_mean": mean(r["design_best_iptm"] for r in rows),
                    "af3_iptm_mean": mean(r["af3"]["iptm"] for r in rows),
                    "af3_holo_binder_plddt_mean_0_100": 100
                    * mean(r["af3"]["binder_plddt"] for r in rows),
                    "af3_apo_binder_plddt_mean_0_100": 100
                    * mean(r["af3"]["apo_binder_plddt"] for r in rows),
                    "af3_apo_holo_rmsd_mean_angstrom": mean(
                        r["af3"]["binder_apo_holo_rmsd_angstrom"] for r in rows
                    ),
                    "af3_screen_passes": sum(
                        r["af3_numeric_screen_passed"] for r in rows
                    ),
                }
            if control is None:
                entry["arms"] = arms
            else:
                entry["by_context"][control] = arms
        summary.append(entry)
    binary, weights = identities.pop()
    return {
        "schema_version": 1,
        "date": "2026-11-30",
        "execution_complete": not missing,
        "scope": "All eleven designers, two MSA conditions, common AF3 validation; not a binding experiment",
        "source_sha256": sources.pop(),
        "fixtures_sha256": hashlib.sha256(
            (base / "fixtures.json").read_bytes()
        ).hexdigest(),
        "artifact_directory": str(base),
        "previous_matching_artifacts": str(previous) if previous is not None else None,
        "reused_designers": reused,
        "designer_provenance": designer_provenance,
        "abmpnn_checkpoint_sha256": mpnn_hashes.pop(),
        "missing_models": missing,
        "completed_design_campaigns": len(records),
        "candidate_assessments": 16 * len(records),
        "winner_af3_predictions": 2 * len(records),
        "validation": {
            "model": "alphafold3",
            "seed": 111,
            "recycles": 3,
            "steps": 200,
            "samples": 1,
            "binary_sha256": binary,
            "weights_sha256": weights,
            "inputs": "Same non-query framework MSA rows and frozen target MSA for both design arms; query refreshed per design; no templates",
        },
        "summary": summary,
        "runs": records,
        "limitations": [
            "AF3 designer uses same-model reassessment; other designers have cross-model AF3 assessment",
            "Only three scaffolds and three paired seeds; hierarchical bootstrap intervals do not establish generalization",
            "Full ESMFold2 uses exact precision in both arms; other designers use native fast defaults",
            "5JYL scFv parent had low AF3 docking confidence in the previous control assessment despite good folding confidence",
            "Candidate assessments include duplicates/cache reuse; confidence and numeric screen passes do not establish binding",
            "Any reused matching campaigns are listed in reused_designers",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--previous",
        type=Path,
        help="Optional matching earlier AF3/Boltz2 experiment artifacts",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--markdown", type=Path, help="Optional complete-study results table"
    )
    args = parser.parse_args()
    if args.output.exists() or (args.markdown and args.markdown.exists()):
        parser.error("Output already exists")
    report = collect(
        args.artifacts.resolve(),
        args.previous.resolve() if args.previous is not None else None,
        allow_partial=args.allow_partial,
    )
    table = markdown_results(report) if args.markdown else None
    save_report(args.output, report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(table)


if __name__ == "__main__":
    main()
