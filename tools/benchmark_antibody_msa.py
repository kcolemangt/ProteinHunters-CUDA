"""Matched-sequence single/framework/full-MSA folding comparison across models."""

import argparse
import copy
import json
import os
import random
import subprocess
import time
from pathlib import Path

from proteinhunters.layout import defaults
from proteinhunters.model_catalog import MODELS
from proteinhunters.native import NativeSession, sha256
from tools.audit_vhh_controls import assess, prediction_job, validate_regions
from tools.validate_gpu import save_report, source_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seeds", default="111")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models, seeds = args.models.split(","), [int(s) for s in args.seeds.split(",")]
    if (
        set(models) - MODELS.keys()
        or len(set(models)) != len(models)
        or len(set(seeds)) != len(seeds)
        or min(seeds) < 0
    ):
        parser.error("Invalid models or seeds")
    fixtures = json.loads(args.fixtures.read_text())
    for case in fixtures["controls"]:
        validate_regions(case)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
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
    report = {
        "scope": fixtures["scope"],
        "fixtures_sha256": sha256(args.fixtures),
        "source_sha256": source_digest(root),
        "seed_list": seeds,
        "recycles": 3,
        "steps": 200,
        "templates": "none",
        "gpu_uuid": gpu,
        "precision_policy": "Default fast, except full esmfold2 uses exact in all conditions because its fast MSA path failed prior controls",
        "cases": [],
        "all_complete": False,
    }
    save_report(output / "report.json", report)
    for model in models:
        paths = defaults(model)
        with NativeSession(
            paths["binary"],
            paths["weights_root"],
            model,
            timeout=1200,
            exact=model == "esmfold2",
            environment={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
        ) as worker:
            for case in fixtures["controls"]:
                for seed in seeds:
                    modes = list(case["alignments"])
                    random.Random(seed).shuffle(modes)
                    for mode in modes:
                        current = copy.deepcopy(case)
                        current["unpaired_msa"] = case["alignments"][mode]
                        name = f"{model}-{case['name']}-{mode}-s{seed}"
                        row = {
                            "case": name,
                            "control": case["name"],
                            "category": case["category"],
                            "model": model,
                            "mode": mode,
                            "seed": seed,
                            "precision": "exact" if model == "esmfold2" else "fast",
                            "complete": False,
                        }
                        started = time.perf_counter()
                        try:
                            result = worker.predict(
                                json.dumps(prediction_job(current)).encode(),
                                output / name,
                                seed=seed,
                                recycles=3,
                                steps=200,
                                samples=1,
                            )
                            regions = [
                                key
                                for key in case["annotation"]["regions"]
                                if key in ("whole", "framework", "cdr")
                                or key.endswith("_framework")
                            ]
                            row.update(
                                assess(result, current, rmsd_regions=regions),
                                complete=True,
                                native_provenance=result["provenance"],
                            )
                        except Exception as error:
                            row["error"] = f"{type(error).__name__}: {error}"
                        row["seconds"] = time.perf_counter() - started
                        report["cases"].append(row)
                        save_report(output / "report.json", report)
                        score = (
                            row.get("regions", {})
                            .get("framework", {})
                            .get("mean_ca_plddt")
                        )
                        print(
                            f"{'DONE' if row['complete'] else 'FAIL'} {name}: framework={score}",
                            flush=True,
                        )
    expected = (
        len(models)
        * len(seeds)
        * sum(len(case["alignments"]) for case in fixtures["controls"])
    )
    report["source_unchanged"] = source_digest(root) == report["source_sha256"]
    report["expected_cases"] = expected
    report["all_complete"] = (
        report["source_unchanged"]
        and len(report["cases"]) == expected
        and all(r["complete"] for r in report["cases"])
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
