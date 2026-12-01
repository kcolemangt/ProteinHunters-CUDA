"""Verify that native complex templates expose geometry between query chains.

Rigidly translate target B by 50 Angstrom. Effective cross-chain features must
change for a complex slot and remain unchanged for separate chain templates.
"""

import argparse
import json
import subprocess
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.template_conditioning import prepare_structural_template
from tools.benchmark_complex_conditioning import (
    conditioned_job,
    read,
    save,
    template_spec,
)


def cross_features(directory, binder_length, total):
    index = {}
    for line in (directory / "model.idx").read_text().splitlines():
        fields = line.split()
        if fields[0] in ("i", "t"):
            index[fields[1]] = (fields[0], int(fields[2]), int(fields[3]))
        elif fields[0] == "m":
            index[fields[1]] = float(fields[2])
    raw = (directory / "model.bin").read_bytes()

    def tensor(name):
        kind, offset, count = index["template.0." + name]
        return np.frombuffer(
            raw, dtype="<i4" if kind == "i" else "<f4", count=count, offset=offset * 4
        ).copy()

    if "template.0.featuresVal" in index:
        count = int(index["template.0.featuresK"])
        values = np.zeros((total, total, int(index["template.featureWidth"])))
        np.put_along_axis(
            values,
            tensor("featuresIdx").reshape(total, total, count),
            tensor("featuresVal").reshape(total, total, count),
            axis=-1,
        )
    else:
        pb = tensor("pseudoBetaMask2d").reshape(total, total)
        bb = tensor("backboneMask2d").reshape(total, total)
        bins = tensor("distogramBin").reshape(total, total)
        unit = tensor("unitVector").reshape(total, total, 3)
        values = np.concatenate(
            [
                pb[..., None],
                bb[..., None],
                (bins * pb)[..., None],
                unit * bb[..., None],
            ],
            axis=-1,
        )
    return values[:binder_length, binder_length:].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    case = read(args.fixtures)["cases"][0]
    job = conditioned_job(case, "complex_template_single")
    job_path = args.output / "input.json"
    save(job_path, job)
    binder_length = len(job["sequences"][0]["protein"]["sequence"])
    total = sum(len(e["protein"]["sequence"]) for e in job["sequences"])
    root = Path(__file__).resolve().parents[1]
    rows = []
    for model in sorted(FRAMEWORK_TEMPLATE_MODELS):
        vectors = {}
        for pose in (False, True):
            for shifted in (False, True):
                directory = args.output / model / f"{pose}-{shifted}"
                directory.mkdir(parents=True)
                spec = template_spec(case, "complex_template_single")
                spec["inter_chain"] = pose
                if shifted:
                    structure = gemmi.make_structure_from_block(
                        gemmi.cif.read_string(spec["mmcif"]).sole_block()
                    )
                    for residue in structure[0]["B"]:
                        for atom in residue:
                            atom.pos.x += 50
                    spec["mmcif"] = structure.make_mmcif_document().as_string()
                flags, _ = prepare_structural_template(job, spec, directory)
                command = [
                    str(root / "native/colabfold-cuda/cpp/featurise/af3-featurise"),
                    str(directory / "features"),
                    "--no-weights",
                    "--family=" + model,
                    "--job=" + str(job_path),
                    *flags,
                ]
                with (directory / "features.log").open("w") as log:
                    subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
                vectors[pose, shifted] = cross_features(
                    directory / "features", binder_length, total
                )
        row = {
            "model": model,
            "separate_translation_delta": float(
                np.abs(vectors[False, True] - vectors[False, False]).sum()
            ),
            "complex_translation_delta": float(
                np.abs(vectors[True, True] - vectors[True, False]).sum()
            ),
        }
        row["passed"] = (
            row["separate_translation_delta"] == 0
            and row["complex_translation_delta"] > 0
        )
        rows.append(row)
        save(
            args.output / "report.json",
            {
                "cases": rows,
                "all_complete": all(r["passed"] for r in rows)
                and len(rows) == len(FRAMEWORK_TEMPLATE_MODELS),
            },
        )
        print(json.dumps(row), flush=True)
    if not all(r["passed"] for r in rows):
        raise SystemExit("Complex-template geometry audit failed")


if __name__ == "__main__":
    main()
