"""Predict holo/apo structures from exported designs using resident native CUDA."""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters import design_scores
from proteinhunters.constraints import Requirements
from proteinhunters.gradients import CYCLIC_RELPOS_FEATURE
from proteinhunters.job_spec import binder_strands
from proteinhunters.layout import apply_defaults, unresolved_message
from proteinhunters.metrics import (
    binder_rg,
    design_metric_record,
    interface_pae_scores,
    native_plddt,
)
from proteinhunters.native import NativeSession, sha256
from proteinhunters.objectives import TargetPlan, score_contexts

NATIVE_RECYCLES = {"boltz2": 3, "chai1": 3}

BONDED_READERS = frozenset({"boltz2", "protenix2", "opendde"})


def read(path):
    """Read a JSON artefact, transparently handling the `.gz` the dedup step leaves.

    Retaining every cycle export is what makes a design re-scorable by a second assessor
    without regenerating it. The storage pass gzips those exports, which silently broke
    exactly that: `cycle_depth_reassess.py` failed on every job with
    `prediction_input.json` missing, because only the `.gz` was on disk.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text())
    packed = path.with_name(path.name + ".gz")
    if packed.is_file():
        import gzip

        with gzip.open(packed, "rt") as handle:
            return json.loads(handle.read())

    return json.loads(path.read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_design(design, model, role):
    job = read(design / "prediction_input.json")
    config = read(design / "configuration.json")

    strands = binder_strands(job)
    entity = job["sequences"][0]
    kind = next(iter(entity))
    targets = job["sequences"][len(strands) :]
    if (
        kind not in ("protein", "dna", "rna")
        or entity[kind].get("id") != "A"
        or not targets
    ):
        raise ValueError(
            "Expected binder chain A (protein, dna or rna) "
            "followed by target components"
        )
    sequence = (design / "generated.fasta").read_text().splitlines()[1]
    if sequence != entity[kind]["sequence"]:
        raise ValueError("Generated sequence and saved input differ")
    if config.get("design_spec"):
        spec = config["design_spec"]
        requirements = Requirements.from_snapshot(spec["requirements"])
        requirements.validate(job)
        TargetPlan.from_snapshot(spec["targets"], job)
        if any(
            sequence[position] != identity
            for position, identity in requirements.fixed.items()
        ):
            raise ValueError("Exported sequence changed a protected motif residue")
    target_hash = hashlib.sha256(
        json.dumps(targets, sort_keys=True).encode()
    ).hexdigest()
    if target_hash != config["target_components_unchanged_sha256"]:
        raise ValueError("Saved target components changed")
    origin = config.get("model", config.get("recipe", {}).get("model"))
    if not origin or (origin == model) != (role == "self"):
        raise ValueError("Prediction model does not match declared validation role")
    if job.get("bondedAtomPairs") and model not in BONDED_READERS:
        raise ValueError(
            f"{model!r} does not read a polymer-polymer bond: the macrocycle would "
            "be folded open while the job declared it closed. Qualified models: "
            + ", ".join(sorted(BONDED_READERS))
        )
    cyclic_relpos = entity[kind].get("cyclic", False)
    if (cyclic_relpos or config.get("cyclic")) and not job.get("bondedAtomPairs"):
        if model not in CYCLIC_RELPOS_FEATURE:
            raise ValueError(
                f"{model!r} does not support wrapped cyclic positional encoding. "
                "Qualified models: " + ", ".join(sorted(CYCLIC_RELPOS_FEATURE))
            )
    validation = {
        "originating_model": origin,
        "prediction_model": model,
        "post_redesign": False,
    }
    if config.get("protected_redesign_record"):
        path = Path(config["protected_redesign_record"])
        if sha256(path) != config["protected_redesign_sha256"]:
            raise ValueError("Protected redesign record changed")
        record = read(path)
        if sequence not in {r["sequence"] for r in record["retained"]}:
            raise ValueError("Sequence is not a retained protected redesign")
        for position, identity in record["protected_identities"].items():
            index = int(position) - 1
            if not 0 <= index < len(sequence) or sequence[index] != identity:
                raise ValueError("Protected residue identity changed")
        validation.update(
            post_redesign=True,
            protected_identities_verified=True,
            protected_redesign_record=str(path),
        )
    if (
        config.get("source_campaign_summary_sha256")
        and sha256(config["source_campaign_summary"])
        != config["source_campaign_summary_sha256"]
    ):
        raise ValueError("Originating generation summary changed")
    return job, config, sequence, target_hash, validation


def publish_fold(result, output, name, *, retention="standard"):
    source = result["structure"]
    destination = output / f"{name}.cif"
    if retention not in ("standard", "debug"):
        raise ValueError("Unknown retention policy")
    summary, full = result["summary"], result["confidence"]
    metrics = {
        key: summary.get(key)
        for key in ("ptm", "iptm", "ranking_score", "fraction_disordered", "has_clash")
    }
    metrics.update(native_plddt(source, full))
    _pae = np.asarray(full["pae"])
    metrics.update(interface_pae_scores(_pae, full["token_chain_ids"], "A"))

    metrics.update(design_scores.pae_scores(_pae, full["token_chain_ids"], "A"))

    _per_target = design_scores.per_target_pae(_pae, full["token_chain_ids"], "A")
    if len(_per_target) > 1:
        metrics["per_target_pae"] = _per_target
        _chain, _worst = design_scores.weakest_target(_per_target)
        metrics["weakest_target_chain"] = _chain
        metrics["weakest_target_i_pae"] = _worst

    # Structure-derived scores need a readable model and, for DSSP, an optional
    # dependency. Their absence leaves the other metrics intact rather than
    # failing the whole record.
    with contextlib.suppress(Exception):
        metrics.update(design_scores.structure_scores(source, "A"))
        metrics.update(design_scores.secondary_structure(source, "A"))

    for key, value in design_scores.plddt_scores(
        full.get("atom_plddts", []), full.get("atom_chain_ids", []), "A"
    ).items():
        current = metrics.get(key)
        if current is None or (isinstance(current, float) and math.isnan(current)):
            metrics[key] = value
    pair = np.asarray(summary.get("chain_pair_iptm", []))
    if pair.ndim == 2 and pair.shape[0] > 1:
        metrics["per_target_confidence"] = design_scores.chain_pair_scores(
            {**summary, "chain_ids": full["token_chain_ids"]}
        )
        metrics["iptm_global"] = metrics["iptm"]
        metrics["iptm"] = float(np.max(pair[0, 1:]))

    if Path(source).suffix.lower() == ".pdb":
        structure = gemmi.read_structure(str(source))
        structure.make_mmcif_document().write_file(str(destination))
        result["provenance"]["published_structure"] = str(destination.resolve())
        result["provenance"]["published_structure_sha256"] = sha256(destination)
        result["provenance"]["structure_conversion"] = "pdb-to-mmcif"
        write(Path(source).parent / "native.json", result["provenance"])
        if retention == "standard":
            Path(source).unlink()
            result["structure"] = destination
    elif retention == "debug":
        shutil.copyfile(source, destination)
    else:
        Path(source).rename(destination)
        result["structure"] = destination
        result["provenance"]["published_structure"] = str(destination.resolve())
        write(Path(source).parent / "native.json", result["provenance"])
    return destination, metrics


def fold_target_contexts(
    worker, job, sequence, output, *, plan, requirements, seed, recycles, retention
):
    """Independently refold every saved target context without design restraints."""
    native_results = {}

    def refold_context(worker, context, sequence, directory):
        directory.mkdir(parents=True, exist_ok=True)
        result = worker.predict(
            json.dumps(context, allow_nan=False).encode(),
            directory / "native-holo",
            seed=seed,
            recycles=recycles,
            steps=200,
            samples=1,
        )
        path, scores = publish_fold(result, directory, "holo", retention=retention)
        native_results[str(path)] = (result, scores)
        return {
            "cif": str(path),
            "iptm": scores["iptm"],
            "ipsae": scores["ipsae"],
            "plddt": scores["plddt"],
            "per_target_confidence": scores.get("per_target_confidence", {}),
            "seconds": result["provenance"]["client_seconds"],
        }

    combined = score_contexts(
        refold_context,
        worker,
        job,
        sequence,
        output,
        plan=plan,
        requirements=requirements,
    )
    result, metrics = native_results[combined["cif"]]
    return combined, result, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda",), default="cuda")
    parser.add_argument("--model", default="alphafold3")
    parser.add_argument("--role", choices=("self", "independent"), default="self")
    parser.add_argument("--design", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--retention",
        choices=("standard", "debug"),
        default="standard",
        help="Standard skips redundant artifacts; debug retains diagnostic copies",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recycles", type=int)
    parser.add_argument("--bucket", type=int, default=256)
    parser.add_argument(
        "--exact",
        action="store_true",
        help="score in fp32 (--exact) instead of the binary default, which "
        "is FAST mixed precision for both cf-af3 and cf-ef2",
    )
    parser.add_argument(
        "--binary", default=os.environ.get("PROTEINHUNTERS_CUDA_BINARY")
    )
    parser.add_argument(
        "--weights-root", default=os.environ.get("PROTEINHUNTERS_CUDA_WEIGHTS_ROOT")
    )
    args = parser.parse_args(argv)
    apply_defaults(args)
    unset = [name for name in ("binary", "weights_root") if not getattr(args, name)]
    if unset:
        parser.error(unresolved_message(unset))
    if args.bucket < 1:
        parser.error("Bucket must be positive")

    recycles = (
        args.recycles
        if args.recycles is not None
        else NATIVE_RECYCLES.get(args.model, 10)
    )
    if recycles < 0 or args.seed < 0:
        parser.error("Seed and recycles must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "invocation.json",
        {
            k: str(v)
            if isinstance(v, Path)
            else [str(p) for p in v]
            if isinstance(v, list)
            else v
            for k, v in vars(args).items()
        },
    )
    rows = []
    started = time.perf_counter()
    try:
        with NativeSession(
            args.binary, args.weights_root, args.model, exact=args.exact
        ) as worker:
            setup = time.perf_counter() - started
            for i, design in enumerate(args.design):
                output = args.output / f"design-{i:03d}"
                output.mkdir()
                try:
                    job, config, sequence, target_hash, validation = check_design(
                        design, args.model, args.role
                    )
                    context_scores = None
                    if config.get("design_spec"):
                        spec = config["design_spec"]
                        requirements = Requirements.from_snapshot(spec["requirements"])
                        plan = TargetPlan.from_snapshot(spec["targets"], job)
                        combined, holo, original_metrics = fold_target_contexts(
                            worker,
                            job,
                            sequence,
                            output / "contexts",
                            plan=plan,
                            requirements=requirements,
                            seed=args.seed,
                            recycles=recycles,
                            retention=args.retention,
                        )
                        holo_path = Path(combined["cif"])
                        holo_metrics = {
                            **original_metrics,
                            "iptm": combined["iptm"],
                            "ipsae": combined["ipsae"],
                            "plddt": combined["plddt"],
                        }
                        context_scores = combined["context_scores"]
                        write(output / "contexts.json", context_scores)
                        validation.update(
                            target_objective=plan.mode,
                            all_target_contexts_refolded=True,
                            requirements_passed=combined["requirements_passed"],
                        )
                    else:
                        holo = worker.predict(
                            design / "prediction_input.json",
                            output / "native-holo",
                            seed=args.seed,
                            recycles=recycles,
                            steps=200,
                            samples=1,
                        )
                        holo_path, holo_metrics = publish_fold(
                            holo, output, "holo", retention=args.retention
                        )
                    if args.retention == "debug":
                        np.savez(
                            output / "confidence_arrays.npz",
                            pae=holo["confidence"]["pae"],
                            token_chain_ids=holo["confidence"]["token_chain_ids"],
                        )
                    write(
                        output / "holo_complete.json",
                        {
                            "structure": str(holo_path),
                            "seconds": holo["provenance"]["client_seconds"],
                            "source": str(design),
                            "target_components_sha256": target_hash,
                        },
                    )
                    apo_job = copy.deepcopy(job)

                    from proteinhunters.job_spec import binder_strands

                    apo_job["sequences"] = apo_job["sequences"][
                        : len(binder_strands(apo_job))
                    ]
                    apo_raw = (
                        json.dumps(apo_job, indent=2, allow_nan=False) + "\n"
                    ).encode()
                    if args.retention == "debug":
                        (output / "apo_input.json").write_bytes(apo_raw)
                    apo = worker.predict(
                        apo_raw,
                        output / "native-apo",
                        seed=args.seed,
                        recycles=recycles,
                        steps=200,
                        samples=1,
                    )
                    apo_path, apo_metrics = publish_fold(
                        apo, output, "apo", retention=args.retention
                    )
                    metrics = design_metric_record(
                        holo_metrics,
                        holo=holo_path,
                        apo=apo_path,
                        apo_metrics=apo_metrics,
                        validation=validation,
                        stage_seconds={
                            "setup": setup,
                            "prediction": holo["provenance"]["client_seconds"],
                            "apo": apo["provenance"]["client_seconds"],
                        },
                    )
                    metrics.update(
                        source=str(design),
                        sequence=sequence,
                        target_components_sha256=target_hash,
                        radius_of_gyration=binder_rg(holo_path, sequence=sequence),
                        holo=str(holo_path),
                        apo=str(apo_path),
                        seed=args.seed,
                        prediction_model=args.model,
                        backend="cuda",
                        recycles=recycles,
                        bucket=args.bucket,
                        native_padding=False,
                        prediction_profile=holo["provenance"],
                        apo_profile=apo["provenance"],
                        post_mpnn_af3_validated=False,
                        independent_validation_complete=args.role == "independent",
                        **(
                            {
                                "context_scores": context_scores,
                                "requirements_passed": combined["requirements_passed"],
                                "target_objective": combined["target_objective"],
                            }
                            if context_scores is not None
                            else {}
                        ),
                    )
                    for key in (
                        "run_id",
                        "selected_by_public_threshold",
                        "generation_selection_failure",
                        "source_export_summary",
                        "source_attempted_initializations",
                        "source_campaign",
                        "source_campaign_summary",
                        "source_campaign_summary_sha256",
                    ):
                        if key in config:
                            metrics[key] = config[key]
                    write(output / "metrics.json", metrics)
                    rows.append(
                        {
                            "source": str(design),
                            "complete": True,
                            "metrics": str(output / "metrics.json"),
                        }
                    )
                except Exception:  # noqa: BLE001 -- Preserve every per-design failure in the denominator.
                    failure = {
                        "source": str(design),
                        "complete": False,
                        "error": traceback.format_exc(),
                    }
                    write(output / "failure.json", failure)
                    rows.append(failure)
                write(args.output / "progress.json", rows)
    except Exception:
        write(args.output / "failure.json", {"error": traceback.format_exc()})
        raise
    finally:
        complete = len(rows) == len(args.design) and all(
            row["complete"] for row in rows
        )
        write(
            args.output / "summary.json",
            {
                "rows": rows,
                "all_complete": complete,
                "production_enabled": False,
                "post_mpnn_quality_qualified": False,
            },
        )
    if not complete:
        raise RuntimeError("One or more predictions failed; partial evidence retained")


if __name__ == "__main__":
    main()
