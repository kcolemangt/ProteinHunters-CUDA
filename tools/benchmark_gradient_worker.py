"""Measure resident design compute without timing CUDA graph reconstruction.

Run with an existing prepared feature archive, for example:
python -m tools.benchmark_gradient_worker --features /path/to/features \
    --weights-root ./weights --output /tmp/gradient-timing --gpu GPU-UUID
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from proteinhunters.design_features import FeatureArchive
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    GradientSession,
    design_bin_centers,
)
from proteinhunters.native import local_dependencies, sha256


def measure_worker(worker, pseudo, repeats=5):
    """Warm each command, then time consecutive calls using its cached graph."""
    timings = {}
    for name, backward in (("forward", False), ("forward_backward", True)):
        worker.evaluate(pseudo, gradient=backward)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            loss, gradient = worker.evaluate(pseudo, gradient=backward)
            samples.append(time.perf_counter() - started)
            if not np.isfinite(loss) or (backward and not np.isfinite(gradient).all()):
                raise ValueError("Nonfinite design loss or gradient")
        timings[f"{name}_s"] = statistics.median(samples)
        timings[f"{name}_samples_s"] = samples
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=GRADIENT_MODELS, default="boltz2")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gpu", required=True, help="CUDA device ordinal or UUID")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--activation-cache-mb", type=int, default=0)
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    ef2 = args.model in EF2_FEATURE
    archive = FeatureArchive(args.features)
    tokens = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
    mask = archive.tensor(
        "design_mask" if ef2 else "batch.designMask", "i", tokens
    ).astype(bool)
    pseudo = np.zeros((tokens, 20), np.float32)
    rng = np.random.default_rng(173)
    pseudo[mask] = rng.uniform(0.025, 0.075, (int(mask.sum()), 20))
    pseudo[mask] /= pseudo[mask].sum(axis=1, keepdims=True)
    root = Path(__file__).resolve().parents[1]
    binary = args.binary or root / "build/grad" / (
        "ef2_design_server" if ef2 else "design_server"
    )
    dependencies = local_dependencies(args.weights_root, args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    with GradientSession(
        binary,
        args.weights_root / ("af3am-" + GRADIENT_MODELS[args.model]),
        args.features,
        args.output / "worker",
        tokens=tokens,
        model=args.model,
        environment={**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu},
        bin_centers=design_bin_centers(args.model),
        msa_mode="detached" if ef2 else "legacy",
        profile_mode="frozen" if ef2 else "position_grad",
        cuda_graph=not args.no_graph,
        bf16=args.precision == "bf16",
        tf32=False,
        activation_cache_mb=args.activation_cache_mb,
        esm_bundle=dependencies[0][1].parent if dependencies else None,
    ) as worker:
        timings = measure_worker(worker, pseudo, args.repeats)
    report = {
        "model": args.model,
        "tokens": tokens,
        "precision": args.precision,
        "cuda_graph": not args.no_graph,
        "repeats": args.repeats,
        "activation_cache_mb": args.activation_cache_mb,
        "binary": str(binary.resolve()),
        "binary_sha256": sha256(binary),
        "features": str(args.features.resolve()),
        "scope": "Consecutive synchronized worker calls after per-command warmup; "
        "zero recycles; excludes graph construction, load, feature preparation, "
        "diffusion and optimizer updates.",
        **timings,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.output / "report.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
