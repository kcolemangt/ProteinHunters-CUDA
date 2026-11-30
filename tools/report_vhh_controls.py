"""Publish compact, region-resolved VHH audit results from retained GPU artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

from proteinhunters.native import sha256
from tools.audit_vhh_controls import assess
from tools.validate_gpu import save_report


def portable(row):
    row = {key: value for key, value in row.items() if key != "structure"}
    if "summary_confidence" in row:
        row["summary_confidence"] = {
            key: value
            for key, value in row["summary_confidence"].items()
            if key != "chain_ids"  # Repeated token-level identifiers, not metrics.
        }
    return row


def upstream_rows(base, msa=False):
    label = "official-af3-msa" if msa else "official-af3"
    fixtures = json.loads(
        (base / ("msa-fixtures.json" if msa else "fixtures.json")).read_text()
    )
    by_name = {case["name"]: case for case in fixtures["controls"]}
    rows = []
    for directory in sorted((base / (label + "-output")).iterdir()):
        name = directory.name
        if not directory.is_dir() or name not in by_name:
            continue
        confidence = json.loads((directory / (name + "_confidences.json")).read_text())
        summary = json.loads(
            (directory / (name + "_summary_confidences.json")).read_text()
        )
        result = {
            "structure": directory / (name + "_model.cif"),
            "confidence": confidence,
            "summary": summary,
        }
        rows.append(
            portable(
                {
                    "control": name,
                    "model": "upstream_alphafold3",
                    "seed": 111,
                    "recycles": 3,
                    "precision": "upstream default",
                    "complete": True,
                    **assess(result, by_name[name]),
                }
            )
        )
    if len(rows) != (5 if msa else 9):
        raise ValueError("Incomplete upstream AF3 controls")
    return {
        "imports": json.loads((base / (label + "-imports.json")).read_text()),
        "rows": rows,
    }


def collect(base):
    sections, identities, sources = {}, {}, set()
    labels = {
        "query_only": ("gpu1", "gpu4"),
        "with_msa": ("msa-gpu1", "msa-gpu4"),
        "esmfold2_msa_exact": ("msa-ef2-exact",),
        "esmfold2_msa_depth": ("ef2-depth",),
    }
    expected = {
        "query_only": 319,
        "with_msa": 55,
        "esmfold2_msa_exact": 5,
        "esmfold2_msa_depth": 10,
    }
    runs = []
    for section, folders in labels.items():
        rows = []
        for folder in folders:
            path = base / folder / "report.json"
            report = json.loads(path.read_text())
            if not report["all_complete"] or not all(
                row["complete"] for row in report["cases"]
            ):
                raise ValueError("Incomplete native audit: " + folder)
            sources.add(report["source_sha256"])
            runs.append(
                {
                    "folder": folder,
                    "report_sha256": sha256(path),
                    **{k: v for k, v in report.items() if k != "cases"},
                }
            )
            for row in report["cases"]:
                if row["model"] not in identities:
                    identity = json.loads(
                        (base / folder / row["case"] / "native.json").read_text()
                    )
                    identities[row["model"]] = {
                        k: identity[k]
                        for k in (
                            "binary_sha256",
                            "weights_sha256",
                            "weights_source",
                            "weight_files_sha256",
                            "dependencies",
                        )
                        if k in identity
                    }
                rows.append(portable(row))
        if len(rows) != expected[section]:
            raise ValueError("Unexpected audit case count: " + section)
        sections[section] = rows
    if len(sources) != 1:
        raise ValueError("Audit mixed different package sources")
    msa_fixtures = json.loads((base / "msa-fixtures.json").read_text())
    for case in msa_fixtures["controls"]:
        case["msa_provenance"]["used_sha256"] = hashlib.sha256(
            case["unpaired_msa"].encode()
        ).hexdigest()
    upstream = {
        "query_only": upstream_rows(base),
        "with_msa": upstream_rows(base, True),
    }
    sampler = [
        portable(row)
        for row in json.loads((base / "af3-sampler/report.json").read_text())["rows"]
    ]
    count = (
        sum(len(rows) for rows in sections.values())
        + len(sampler)
        + sum(len(r["rows"]) for r in upstream.values())
    )
    return {
        "schema_version": 1,
        "date": "2026-11-29",
        "scope": "Positive controls and precision/MSA sensitivity; not a held-out benchmark or binding validation",
        "source_sha256": sources.pop(),
        "artifact_directory": str(base),
        "execution_complete": True,
        "scientific_qualification": "Model- and input-dependent; fast ESMFold2 with MSA failed these structural controls",
        "prediction_count": count,
        "seed": 111,
        "templates": "none",
        "upstream_af3_commit": "5e23d45bff3a4c1993516ead2ec848cb42d64c1a",
        "model_provenance": identities,
        "runs": runs,
        "msa_provenance": {
            case["name"]: case["msa_provenance"] for case in msa_fixtures["controls"]
        },
        **sections,
        "upstream_alphafold3": upstream,
        "af3_sampler_diagnostics": sampler,
        "limitations": [
            "One seed, two experimental VHHs and one design scaffold; known structures may be in training data",
            "MSA comparison uses five unchanged apo controls, not a rerun of the 40 CDR pilot winners",
            "First 1024 search rows retained; native models may subsample further",
            "No claim of full numerical parity with upstream implementations",
            "Framework pLDDT is not binding confidence; experimental RMSDs are independently aligned by region",
            "Fast ESMFold2 MSA failure is unresolved; exact mode is a tested workaround on these controls",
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
