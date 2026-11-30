"""Check restraint-only sequence gradients against finite differences per model.

This isolates the new scalar from the legacy design loss, checks that its
sequence gradient is nonzero, and compares three independent directional
derivatives. It establishes differentiable conditioning, not binder quality.
"""

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path

import numpy as np

from proteinhunters.constraints import Requirements, write_distance_groups
from proteinhunters.design_features import FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    GradientSession,
    design_bin_centers,
    restraint_bin_centers,
)
from proteinhunters.initialization import AA20
from proteinhunters.layout import defaults
from proteinhunters.model_catalog import local_dependencies


def probe(model, job, requirements, output, paths, environment):
    ef2 = model in EF2_FEATURE
    bundle = Path(paths["weights_root"]) / ("af3am-" + GRADIENT_MODELS[model])
    features, preparation = prepare_protein_design(
        json.dumps(job).encode(),
        output / "preparation",
        binary=paths["featurizer"],
        seed=7,
        msa_rows=32,
        model=model,
        environment=environment,
        **({"fold_bundle": bundle} if ef2 else {}),
    )
    archive = FeatureArchive(features)
    n = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
    mask = archive.tensor("design_mask" if ef2 else "batch.designMask", "i", n).astype(
        bool
    )
    groups = requirements.distance_groups(
        job, archive, ef2=ef2, bin_centers=restraint_bin_centers(model)
    )
    if not groups:
        raise ValueError("Qualification needs at least one distance-restraint group")
    restraint_path = write_distance_groups(output / "restraints.txt", groups)
    binary = Path(paths["gradient_binary"])
    if ef2:
        binary = binary.with_name("ef2_design_server")
    dependencies = local_dependencies(paths["weights_root"], model)
    pseudo = np.zeros((n, 20), dtype=np.float32)
    pseudo[mask] = 0.05
    for index, identity in requirements.fixed.items():
        token = np.flatnonzero(mask)[index]
        pseudo[token] = 0
        pseudo[token, AA20.index(identity)] = 1
    active = mask.copy()
    for index in requirements.fixed:
        active[np.flatnonzero(mask)[index]] = False
    if not active.any():
        raise ValueError("Qualification requires at least one mutable binder position")
    with GradientSession(
        binary,
        bundle,
        features,
        output / "gradient",
        tokens=n,
        environment=environment,
        model=model,
        bin_centers=design_bin_centers(model),
        msa_mode="detached" if ef2 else "legacy",
        profile_mode="frozen" if ef2 else "position_grad",
        tf32=False,
        bf16=False,
        cuda_graph=False,
        esm_bundle=dependencies[0][1].parent if dependencies else None,
        distance_restraints=restraint_path,
    ) as worker:
        weights = {"w_inter": 0.0, "w_intra": 0.0, "w_helix": 0.0}
        loss, gradient = worker.evaluate(pseudo, **weights)
        analytical, numerical = [], []
        rng = np.random.default_rng(173)
        for _ in range(3):
            direction = np.zeros_like(pseudo)
            values = rng.normal(size=(int(active.sum()), 20))
            values -= values.mean(axis=1, keepdims=True)
            values /= np.linalg.norm(values)
            direction[active] = values
            estimates = []
            for epsilon in (0.02, 0.01):
                plus = worker.evaluate(
                    pseudo + epsilon * direction, gradient=False, **weights
                )[0]
                minus = worker.evaluate(
                    pseudo - epsilon * direction, gradient=False, **weights
                )[0]
                estimates.append((plus - minus) / (2 * epsilon))
            analytical.append(float(np.sum(gradient * direction)))
            numerical.append((4 * estimates[1] - estimates[0]) / 3)
        analytical, numerical = np.asarray(analytical), np.asarray(numerical)
        error = float(np.linalg.norm(analytical - numerical))
        relative = error / max(
            float(np.linalg.norm(analytical) + np.linalg.norm(numerical)), 1e-8
        )
        norm = float(np.linalg.norm(gradient[active]))
        return {
            "model": model,
            "loss": loss,
            "mutable_gradient_norm": norm,
            "analytical": analytical.tolist(),
            "finite_difference": numerical.tolist(),
            "relative_error": relative,
            "absolute_error": error,
            "groups": len(groups),
            "protocol": worker.protocol_version,
            "preparation": preparation,
            "passed": norm > 1e-7 and (relative < 0.03 or error < 1e-4),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--models", default=",".join(GRADIENT_MODELS))
    parser.add_argument("--weights-root", type=Path)
    parser.add_argument("--gradient-binary", type=Path)
    parser.add_argument("--featurizer", type=Path)
    args = parser.parse_args(argv)
    models = args.models.split(",")
    if set(models) - GRADIENT_MODELS.keys() or args.gpu < 0:
        parser.error("Unknown model or invalid physical GPU index")
    job = json.loads(args.job.read_text())
    requirements = Requirements.from_snapshot(json.loads(args.requirements.read_text()))
    requirements.validate(job)
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(args.gpu),
                "--query-gpu=uuid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": "FP32 restraint-only directional sequence derivatives; no quality claim",
        "models": [],
        "all_passed": False,
    }
    for model in models:
        paths = defaults(model)
        for name in ("weights_root", "gradient_binary", "featurizer"):
            if getattr(args, name) is not None:
                paths[name] = getattr(args, name)
        try:
            result = probe(
                model, job, requirements, args.output / model, paths, environment
            )
        except Exception:
            result = {"model": model, "passed": False, "error": traceback.format_exc()}
        report["models"].append(result)
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            f"{'PASS' if result['passed'] else 'FAIL'} {model}: {result.get('relative_error', result.get('error'))}",
            flush=True,
        )
    report["all_passed"] = all(row["passed"] for row in report["models"])
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
