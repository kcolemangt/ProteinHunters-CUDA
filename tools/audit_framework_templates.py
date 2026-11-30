"""Check that native folding reads masked framework geometry, not just its file.

Each model predicts the same query without an MSA, with a native framework
template, and with a deliberately distorted framework template. The distorted
control is a feature-consumption check, not a proposed antibody structure.
"""

import argparse
import copy
import json
import os
import subprocess
from pathlib import Path

import gemmi

from proteinhunters.framework_template import (
    FRAMEWORK_TEMPLATE_MODELS,
    framework_template,
)
from proteinhunters.layout import defaults
from proteinhunters.metrics import binder_apo_holo_rmsd
from proteinhunters.model_catalog import MODELS
from proteinhunters.native import NativeSession
from tools.audit_vhh_controls import assess, prediction_job
from tools.validate_gpu import save_report, source_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--control", default="1ri8")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = args.models.split(",")
    if set(models) - MODELS.keys() or len(models) != len(set(models)):
        parser.error("Unknown or duplicate models")
    case = next(
        c
        for c in json.loads(args.fixtures.read_text())["controls"]
        if c["name"] == args.control
    )
    case = {**case, "target": None}
    case.pop("target_msa", None)
    case.pop("unpaired_msa", None)
    entry, metadata = framework_template(
        args.structure,
        case["sequence"],
        case["annotation"]["regions"]["cdr"],
        chain=args.chain,
        positions=case["annotation"]["regions"]["framework"],
    )
    distorted = copy.deepcopy(entry)
    structure = gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                atom.pos = gemmi.Position(
                    atom.pos.x * 1.5, atom.pos.y * 1.5, atom.pos.z * 1.5
                )
    distorted["mmcif"] = structure.make_mmcif_document().as_string()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    report = {
        "source_sha256": source_digest(root),
        "template": metadata,
        "control": args.control,
        "protocol": "Apo, no MSA, seed 111, three recycles, 200 steps, one sample; geometry control scales framework by 1.5",
        "models": [],
        "cases": [],
        "all_complete": False,
    }
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid:
        parser.error("Expected one physical GPU")
    for model in models:
        row = {"model": model, "supported": model in FRAMEWORK_TEMPLATE_MODELS}
        report["models"].append(row)
        if not row["supported"]:
            row["reason"] = (
                "ESMFold2 companion trunk does not consume structural templates"
            )
            continue
        try:
            paths = defaults(model)
            with NativeSession(
                paths["binary"],
                paths["weights_root"],
                model,
                environment={**os.environ, "CUDA_VISIBLE_DEVICES": uuid},
            ) as worker:
                results = {}
                for mode, template in (
                    ("single", None),
                    ("framework", entry),
                    ("distorted", distorted),
                ):
                    job = prediction_job(case)
                    if template is not None:
                        job["sequences"][0]["protein"]["templates"] = [template]
                    result = worker.predict(
                        json.dumps(job).encode(),
                        output / model / mode,
                        seed=111,
                        recycles=3,
                        steps=200,
                        samples=1,
                    )
                    assessment = assess(result, case)
                    record = {
                        "model": model,
                        "mode": mode,
                        **assessment,
                        "binary_sha256": result["provenance"]["binary_sha256"],
                        "weights_sha256": result["provenance"]["weights_sha256"],
                    }
                    results[mode] = record
                    report["cases"].append(record)
                    save_report(output / "report.json", report)
                rmsd = binder_apo_holo_rmsd(
                    results["framework"]["structure"], results["distorted"]["structure"]
                )
                row.update(
                    complete=True,
                    geometry_response_ca_rmsd_angstrom=rmsd,
                    geometry_read=rmsd > 1e-4,
                )
                print(model, "geometry RMSD", rmsd, flush=True)
        except Exception as error:
            row.update(complete=False, error=f"{type(error).__name__}: {error}")
            print(model, row["error"], flush=True)
        save_report(output / "report.json", report)
    report["source_unchanged"] = report["source_sha256"] == source_digest(root)
    report["all_complete"] = report["source_unchanged"] and all(
        not r["supported"]
        or (r.get("complete", False) and r.get("geometry_read", False))
        for r in report["models"]
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
