"""Gradient half of the design-stability qualification in docs/release.md.

For each designer this prepares features fresh, then evaluates one fixed
pseudo-sequence under repeated BF16 runs, an FP32 reference, and a BF16 run
without CUDA graphs. It reports the raw losses, the repeat spread, and the
gradient cosines across precision and graph mode.

A lower cross-precision cosine is not by itself a failure, and a high cosine is
not evidence of design quality. This tool establishes repeatability and
agreement only; the end-to-end design comparison is a separate step.

Features are always prepared here rather than reused, because a qualified worker
does not qualify a cache produced by a different featurizer.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import pathlib
from pathlib import Path

import numpy as np

from proteinhunters.design_features import FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    GradientSession,
    design_bin_centers,
)
from proteinhunters.native import local_dependencies, sha256

ROOT = Path(__file__).resolve().parents[1]

# Each evaluation needs its own worker directory; repeats of one arm would
# otherwise collide on a path that already exists.
_EVALUATION = itertools.count()


def cosine(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.shape != b.shape:
        return None
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denominator) or denominator == 0.0:
        return None
    return float(np.dot(a, b) / denominator)


def evaluate(model, features, tokens, pseudo, weights_root, gpu, *, bf16, graph):
    """One worker evaluation at a fixed pseudo-sequence and feature state."""
    ef2 = model in EF2_FEATURE
    binary = ROOT / "build/grad" / ("ef2_design_server" if ef2 else "design_server")
    dependencies = local_dependencies(weights_root, model)
    arm = f"{'bf16' if bf16 else 'fp32'}-{'graph' if graph else 'nograph'}"
    output = features.parent / f"worker-{arm}-{next(_EVALUATION)}"
    with GradientSession(
        binary,
        weights_root / ("af3am-" + GRADIENT_MODELS[model]),
        features,
        output,
        tokens=tokens,
        model=model,
        environment={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
        bin_centers=design_bin_centers(model),
        msa_mode="detached" if ef2 else "legacy",
        profile_mode="frozen" if ef2 else "position_grad",
        cuda_graph=graph,
        bf16=bf16,
        tf32=False,
        esm_bundle=dependencies[0][1].parent if dependencies else None,
    ) as worker:
        loss, gradient = worker.evaluate(pseudo, gradient=True)
    return (
        float(loss),
        np.asarray(gradient, dtype=np.float64),
        str(binary),
        sha256(binary),
    )


def qualify(model, weights_root, gpu, workdir, repeats, design_input, msa_rows):
    ef2 = model in EF2_FEATURE
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    fold_bundle = weights_root / ("af3am-" + GRADIENT_MODELS[model])
    features, _ = prepare_protein_design(
        design_input.read_bytes(),
        workdir / "preparation",
        binary=ROOT / "native/colabfold-cuda/cpp/featurise/af3-featurise",
        model=model,
        seed=7,
        msa_rows=msa_rows,
        environment=environment,
        **({"fold_bundle": fold_bundle} if ef2 else {}),
    )
    features = Path(features)
    archive = FeatureArchive(features)
    tokens = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
    mask = archive.tensor(
        "design_mask" if ef2 else "batch.designMask", "i", tokens
    ).astype(bool)
    pseudo = np.zeros((tokens, 20), np.float32)
    generator = np.random.default_rng(173)
    pseudo[mask] = generator.uniform(0.025, 0.075, (int(mask.sum()), 20))
    pseudo[mask] /= pseudo[mask].sum(axis=1, keepdims=True)

    record = {
        "model": model,
        "tokens": int(tokens),
        "repeats": repeats,
        "design_input": design_input.name,
        "msa_rows": msa_rows,
    }
    bf16_runs = [
        evaluate(
            model, features, tokens, pseudo, weights_root, gpu, bf16=True, graph=True
        )
        for _ in range(repeats)
    ]
    # Record the worker as a repository-relative path. An absolute path names
    # the operator's filesystem, which must not reach a published record; the
    # digest below is what identifies the binary.
    binary = pathlib.Path(bf16_runs[0][2])
    try:
        binary = binary.relative_to(ROOT)
    except ValueError:
        binary = pathlib.Path(binary.name)
    record["binary"] = binary.as_posix()
    record["binary_sha256"] = bf16_runs[0][3]
    losses = [r[0] for r in bf16_runs]
    gradients = [r[1] for r in bf16_runs]
    record["bf16_losses"] = losses
    record["bf16_loss_spread"] = float(max(losses) - min(losses))
    record["bf16_repeat_min_cosine"] = min(
        (cosine(gradients[0], g) for g in gradients[1:]), default=1.0
    )
    record["bf16_gradient_finite"] = all(bool(np.isfinite(g).all()) for g in gradients)

    reference = evaluate(
        model, features, tokens, pseudo, weights_root, gpu, bf16=False, graph=True
    )
    record["fp32_loss"] = reference[0]
    record["fp32_gradient_finite"] = bool(np.isfinite(reference[1]).all())
    record["cross_precision_cosine"] = cosine(gradients[0], reference[1])
    record["cross_precision_loss_delta"] = float(losses[0] - reference[0])

    try:
        nograph = evaluate(
            model, features, tokens, pseudo, weights_root, gpu, bf16=True, graph=False
        )
        record["no_graph_cosine"] = cosine(gradients[0], nograph[1])
        record["no_graph_loss_delta"] = float(losses[0] - nograph[0])
    except Exception as error:  # recorded, not swallowed
        record["no_graph_cosine"] = None
        record["no_graph_unsupported"] = str(error)[:200]
    return record


def design_input_identity(path):
    """Name the design input without naming the operator's filesystem.

    The input may live outside the repository, so an absolute path would put a
    host path in a published record. The digest is what identifies it.
    """
    path = pathlib.Path(path)
    try:
        name = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        name = "external:" + path.name
    identity = {"name": name}
    with contextlib.suppress(OSError):
        identity["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return identity


def progress_line(record):
    """One readable line per designer; the full data goes to the report."""
    if "error" in record:
        return f"{record['model']:<14} ERROR {record['error'][:90]}"

    def number(key, spec=".6f"):
        value = record.get(key)
        return format(value, spec) if isinstance(value, float) else str(value)

    return (
        f"{record['model']:<14} tokens={record['tokens']:<5} "
        f"bf16_spread={number('bf16_loss_spread', '.3e')} "
        f"repeat_cos={number('bf16_repeat_min_cosine')} "
        f"xprecision_cos={number('cross_precision_cosine')} "
        f"nograph_cos={number('no_graph_cosine')}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="CUDA device ordinal or UUID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, default=ROOT / "weights")
    parser.add_argument("--models", default=",".join(sorted(GRADIENT_MODELS)))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "examples/design/prediction_input.json",
        help="Design input JSON. The default is a 24-token smoke case, not the "
        "120-residue binder workload the qualification protocol specifies.",
    )
    parser.add_argument("--msa-rows", type=int, default=32)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    records, failures = [], []
    for model in [m for m in args.models.split(",") if m]:
        workdir = args.output / model
        workdir.mkdir(parents=True, exist_ok=True)
        try:
            record = qualify(
                model,
                args.weights_root,
                args.gpu,
                workdir,
                args.repeats,
                args.input,
                args.msa_rows,
            )
        except Exception as error:  # a failed model stays in the record
            record = {"model": model, "error": str(error)[:400]}
            failures.append(model)
        records.append(record)
        print(progress_line(record), flush=True)

    report = {
        "record": "ProteinHunters-CUDA design stability, gradient half",
        "gpu": args.gpu,
        "design_input": design_input_identity(args.input),
        "msa_rows": args.msa_rows,
        "scope": (
            "Repeatability and cross-precision/graph agreement at one fixed "
            "pseudo-sequence and freshly prepared features, for the named design "
            "input only. Establishes no design quality, and does not cover the "
            "binder lengths, targets, seeds or MSA depths of the qualification "
            "protocol unless --input and --msa-rows were set to match them. "
            "The end-to-end design comparison is a separate step."
        ),
        "models": len(records),
        "failed": failures,
        "results": records,
    }
    (args.output / "stability-report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("\nreport:", args.output / "stability-report.json")


if __name__ == "__main__":
    main()
