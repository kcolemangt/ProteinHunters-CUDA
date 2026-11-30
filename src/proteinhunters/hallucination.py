"""Native protein-target hallucination orchestration (unqualified release)."""

import copy
import json
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from proteinhunters.constraints import Requirements, write_distance_groups
from proteinhunters.design_features import FeatureArchive
from proteinhunters.featurization import prepare_protein_design
from proteinhunters.gradients import (
    EF2_FEATURE,
    GRADIENT_MODELS,
    REDUCED_PRECISION_UNVERIFIED,
    SUMMED_FEATURE,
    GradientSession,
    design_bin_centers,
    restraint_bin_centers,
)
from proteinhunters.initialization import AA20, design_distribution
from proteinhunters.objectives import TargetPlan, reduce_losses
from proteinhunters.optimization import optimize
from proteinhunters.schedules import ppi_stage_iters
from proteinhunters.sequence_constraints import fixed_token_arrays, restore_fixed

BOLTZDESIGN_PPI = {
    "recipe": "boltzdesign_ppi",
    "msa_rows": 1024,
    "msa_mode": "boltzdesign",
    "profile_mode": "mean",
    "recycles": 0,
    "zero_deletions": True,
    "normalize_gradient": True,
    "schedule": "boltzdesign_ppi",
    "tf32": False,
    "bf16": True,
}


def default_recipe(model):
    recipe = dict(BOLTZDESIGN_PPI)
    if model in EF2_FEATURE:
        recipe.update(msa_mode="detached", profile_mode="frozen", bf16=True)
    return recipe


class _SerialGradientSession:
    """Lease one native context per evaluation, bounding GPU activation memory.

    Contexts are evaluated at the same sequence before reducing their losses.
    Reopening costs startup time but avoids retaining several full gradient
    models, particularly with deep MSAs. Every evaluation keeps its native log.
    """

    supports_feature_refresh = True

    def __init__(self, factory, features, output):
        self.factory, self.features, self.output = factory, features, Path(output)
        self.evaluations = 0

    def evaluate(self, pseudo, **kwargs):
        directory = self.output / f"evaluation-{self.evaluations:06d}"
        self.evaluations += 1
        with self.factory(self.features, directory) as worker:
            return worker.evaluate(pseudo, **kwargs)

    def refresh_features(self, features):
        self.features = features
        return True

    def close(self):
        # evaluate() owns and closes every process, including on exceptions.
        pass


def hallucinate(
    job,
    output,
    *,
    featurizer,
    gradient_binary,
    weights_root,
    model="boltz2",
    recipe=None,
    seed,
    steps=125,
    learning_rate=0.2,
    initialization="gumbel_softmax",
    scale=2.0,
    optimizer="sgd",
    retention="standard",
    environment=None,
    fixed_positions=None,
    refresh_features_every=None,
    loss_weights=None,
    w_apo=0.0,
    requirements=None,
    target_plan=None,
):
    "Return a sequence for the common fold→MPNN→refold workflow."
    if (
        type(steps) is not int
        or steps < 0
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Invalid hallucination steps or learning rate")
    if optimizer not in ("sgd", "adam"):
        raise ValueError("Unsupported hallucination optimizer")
    if refresh_features_every is None:
        refresh_features_every = 1 if model in EF2_FEATURE else 0
    if type(refresh_features_every) is not int or refresh_features_every < 0:
        raise ValueError("refresh_features_every must be a nonnegative integer")
    if not np.isfinite(w_apo) or w_apo < 0:
        raise ValueError("w_apo must be a finite nonnegative weight")
    requirements = requirements or Requirements()
    target_plan = target_plan or TargetPlan()
    original = json.loads(
        Path(job).read_bytes() if isinstance(job, (str, Path)) else bytes(job)
    )
    requirements.validate(original)
    contexts = target_plan.contexts(original)
    primary_name, primary_job = contexts[0]
    job = json.dumps(primary_job, allow_nan=False).encode()
    fixed_positions = dict(fixed_positions or {})
    for position, identity in requirements.fixed.items():
        if position in fixed_positions and fixed_positions[position] != identity:
            raise ValueError("Motif conflicts with a fixed residue identity")
        fixed_positions[position] = identity
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    recipe = dict(default_recipe(model) if recipe is None else recipe)
    if set(recipe) != set(BOLTZDESIGN_PPI):
        raise ValueError(
            f"A hallucination recipe needs exactly {sorted(BOLTZDESIGN_PPI)}"
        )

    supported_models = set(GRADIENT_MODELS)
    if model not in supported_models:
        raise ValueError(
            f"Hallucination has no verified gradients for {model!r}; "
            f"supported: {', '.join(sorted(supported_models))}"
        )

    if recipe["bf16"] and model in REDUCED_PRECISION_UNVERIFIED:
        raise ValueError(
            f"{model} has no verified bf16 backward; pass "
            "--hallucination-precision fp32, or measure it first"
        )
    bundle = Path(weights_root) / ("af3am-" + GRADIENT_MODELS[model])
    if model in EF2_FEATURE and Path(gradient_binary).name == "design_server":
        gradient_binary = Path(gradient_binary).with_name("ef2_design_server")

    from proteinhunters.model_catalog import local_dependencies

    dependencies = local_dependencies(weights_root, model)
    if len(dependencies) > 1:
        raise ValueError(
            f"{model} declares several language-model bundles; the gradient "
            "worker takes one --esm-bundle"
        )
    esm_bundle = dependencies[0][1].parent if dependencies else None
    record = {
        "status": "running",
        "model": model,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "initialization": initialization,
        "scale": scale,
        "optimizer": optimizer,
        **recipe,
        "native_bins": model in SUMMED_FEATURE,
        "scientific_parity_qualified": False,
        "refresh_features_every": refresh_features_every,
        "loss_weights": dict(loss_weights or {}),
        "w_apo": float(w_apo),
        "feature_refreshes": [],
        "feature_refresh_skips": [],
        "language_model_gradient": False,
        "feature_refresh_policy": "native re-featurization; resident update when supported",
        "loss_comparison_conditioning": "last prepared feature batch",
        "fixed_positions": dict(fixed_positions or {}),
        "target_objective": target_plan.mode,
        "target_contexts": [name for name, _ in contexts],
        "context_worker_policy": "serial" if len(contexts) > 1 else "resident",
        "distance_restraints": {},
        "context_evaluations": [],
    }
    started = time.perf_counter()
    try:
        preparation_options = {"fold_bundle": bundle} if model in EF2_FEATURE else {}
        features, preparation = prepare_protein_design(
            job,
            output / "preparation",
            binary=featurizer,
            seed=seed,
            msa_rows=recipe["msa_rows"],
            zero_deletions=True,
            retention=retention,
            environment=environment,
            model=model,
            **preparation_options,
        )
        archive = FeatureArchive(features)
        token_key = "meta/tokens" if model in EF2_FEATURE else "batch.tokens"
        mask_key = "design_mask" if model in EF2_FEATURE else "batch.designMask"
        n = archive.metadata(token_key)
        mask = archive.tensor(mask_key, "i", n).astype(bool)
        fixed_token_arrays(mask, fixed_positions)
        initial = design_distribution(
            mask, seed=seed, scale=scale, mode=initialization, omit="C"
        )
        if steps == 0:
            result = {
                "sequence": "".join(AA20[i] for i in initial[mask].argmax(-1)),
                "history": [],
                "control": "initial distribution argmax, zero gradient steps",
            }
        else:
            with ExitStack() as sessions:

                def start_worker(current_features, directory, context_job=primary_job):
                    current_archive = FeatureArchive(current_features)
                    current_tokens = current_archive.metadata(token_key)
                    groups = (
                        requirements.distance_groups(
                            context_job,
                            current_archive,
                            ef2=model in EF2_FEATURE,
                            bin_centers=restraint_bin_centers(model),
                        )
                        if requirements.active
                        else []
                    )
                    groups.extend(
                        target_plan.distance_groups(
                            context_job, current_archive, ef2=model in EF2_FEATURE
                        )
                    )
                    restraint_path = (
                        write_distance_groups(
                            Path(current_features).parent / "distance-restraints.txt",
                            groups,
                        )
                        if groups
                        else None
                    )
                    record["distance_restraints"][
                        str(directory.relative_to(output))
                    ] = len(groups)

                    def open_worker(worker_features, worker_directory):
                        return GradientSession(
                            gradient_binary,
                            bundle,
                            worker_features,
                            worker_directory,
                            tokens=current_tokens,
                            environment=environment,
                            model=model,
                            bin_centers=design_bin_centers(model),
                            tf32=recipe["tf32"],
                            bf16=recipe["bf16"],
                            recycles=recipe["recycles"],
                            msa_mode=recipe["msa_mode"],
                            profile_mode=recipe["profile_mode"],
                            esm_bundle=esm_bundle,
                            **(
                                {"distance_restraints": restraint_path}
                                if restraint_path
                                else {}
                            ),
                        )

                    if len(contexts) > 1:
                        return _SerialGradientSession(
                            open_worker, current_features, directory
                        )
                    return sessions.enter_context(
                        open_worker(current_features, directory)
                    )

                worker = start_worker(features, output / "gradient")
                additional = []
                for name, context_job in contexts[1:]:
                    directory = output / name
                    context_features, context_preparation = prepare_protein_design(
                        json.dumps(context_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=seed,
                        msa_rows=recipe["msa_rows"],
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        **preparation_options,
                    )
                    context_archive = FeatureArchive(context_features)
                    context_tokens = context_archive.metadata(token_key)
                    context_mask = context_archive.tensor(
                        mask_key, "i", context_tokens
                    ).astype(bool)
                    if int(context_mask.sum()) != int(mask.sum()):
                        raise ValueError(
                            "Target context changed the designed binder length"
                        )
                    additional.append(
                        {
                            "name": name,
                            "job": context_job,
                            "mask": context_mask,
                            "worker": start_worker(
                                context_features, directory / "gradient", context_job
                            ),
                            "preparation": context_preparation,
                        }
                    )
                hard_boundary = (
                    sum(ppi_stage_iters(steps)[:2])
                    if recipe["schedule"] == "boltzdesign_ppi"
                    else -1
                )
                raw = (
                    Path(job).read_bytes()
                    if isinstance(job, (str, Path))
                    else bytes(job)
                )
                full_job = json.loads(raw)
                source_job = full_job if refresh_features_every else None
                prepared_sequence = full_job["sequences"][0]["protein"]["sequence"]

                apo_worker = apo_mask = None

                def start_apo(hard_sequence, directory):
                    apo_job = copy.deepcopy(full_job)
                    apo_job["sequences"] = apo_job["sequences"][:1]
                    if hard_sequence is not None:
                        apo_job["sequences"][0]["protein"]["sequence"] = hard_sequence
                    apo_features, apo_prep = prepare_protein_design(
                        json.dumps(apo_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=seed,
                        msa_rows=recipe["msa_rows"],
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        allow_single_chain=True,
                        **preparation_options,
                    )
                    apo_archive = FeatureArchive(apo_features)
                    tokens = apo_archive.metadata(token_key)
                    if tokens != int(mask.sum()):
                        raise ValueError(
                            "Apo featurisation changed the binder token count: "
                            f"{tokens} against {int(mask.sum())}"
                        )
                    local = apo_archive.tensor(mask_key, "i", tokens).astype(bool)
                    if not local.all():
                        raise ValueError(
                            "The apo binder must be designed at every position"
                        )
                    return sessions.enter_context(
                        GradientSession(
                            gradient_binary,
                            bundle,
                            apo_features,
                            directory / "gradient",
                            tokens=tokens,
                            environment=environment,
                            model=model,
                            bin_centers=design_bin_centers(model),
                            tf32=recipe["tf32"],
                            bf16=recipe["bf16"],
                            recycles=recipe["recycles"],
                            msa_mode=recipe["msa_mode"],
                            profile_mode=recipe["profile_mode"],
                            esm_bundle=esm_bundle,
                        )
                    ), apo_prep

                if w_apo:
                    apo_worker, apo_preparation = start_apo(None, output / "apo")
                    apo_mask = mask
                    record["apo_preparation"] = apo_preparation

                previous_refresh = [None]

                def refresh(step, hard_sequence):
                    nonlocal worker, apo_worker, prepared_sequence
                    if (
                        not refresh_features_every
                        or step == 0
                        or (
                            step % refresh_features_every != 0 and step != hard_boundary
                        )
                    ):
                        return
                    if hard_sequence == prepared_sequence:
                        record["feature_refresh_skips"].append(
                            {"before_step": step, "reason": "unchanged_sequence"}
                        )
                        return
                    refresh_started = time.perf_counter()
                    resident = getattr(worker, "supports_feature_refresh", False)
                    if not resident:
                        worker.close()
                    refreshed_job = copy.deepcopy(source_job)
                    refreshed_job["sequences"][0]["protein"]["sequence"] = hard_sequence
                    directory = output / "refresh" / f"step-{step:04d}"
                    updated, updated_record = prepare_protein_design(
                        json.dumps(refreshed_job, allow_nan=False).encode(),
                        directory / "preparation",
                        binary=featurizer,
                        seed=seed,
                        msa_rows=recipe["msa_rows"],
                        zero_deletions=True,
                        retention=retention,
                        environment=environment,
                        model=model,
                        **preparation_options,
                    )
                    updated_archive = FeatureArchive(updated)
                    if updated_archive.metadata(token_key) != n or not np.array_equal(
                        updated_archive.tensor(mask_key, "i", n).astype(bool), mask
                    ):
                        raise ValueError(
                            "Feature refresh changed token layout or design mask"
                        )
                    worker_policy = (
                        "serial"
                        if isinstance(worker, _SerialGradientSession)
                        else "resident"
                    )
                    if not resident or not worker.refresh_features(updated):
                        if resident:
                            worker.close()
                        worker = start_worker(updated, directory / "gradient")
                        worker_policy = "restart"
                    if w_apo:
                        apo_worker.close()
                        apo_worker, _ = start_apo(hard_sequence, directory / "apo")
                    for context in additional:
                        context_job = copy.deepcopy(context["job"])
                        context_job["sequences"][0]["protein"]["sequence"] = (
                            hard_sequence
                        )
                        context_directory = (
                            output / context["name"] / "refresh" / f"step-{step:04d}"
                        )
                        updated_context, _ = prepare_protein_design(
                            json.dumps(context_job, allow_nan=False).encode(),
                            context_directory / "preparation",
                            binary=featurizer,
                            seed=seed,
                            msa_rows=recipe["msa_rows"],
                            zero_deletions=True,
                            retention=retention,
                            environment=environment,
                            model=model,
                            **preparation_options,
                        )
                        updated_archive = FeatureArchive(updated_context)
                        context_tokens = updated_archive.metadata(token_key)
                        if not np.array_equal(
                            updated_archive.tensor(
                                mask_key, "i", context_tokens
                            ).astype(bool),
                            context["mask"],
                        ):
                            raise ValueError(
                                "Feature refresh changed a target context's binder mask"
                            )
                        local_worker = context["worker"]
                        if not getattr(
                            local_worker, "supports_feature_refresh", False
                        ) or not local_worker.refresh_features(updated_context):
                            local_worker.close()
                            context["worker"] = start_worker(
                                updated_context,
                                context_directory / "gradient",
                                context_job,
                            )
                    prepared_sequence = hard_sequence

                    if retention == "standard" and previous_refresh[0] is not None:
                        for dead in (
                            previous_refresh[0] / "preparation" / "features",
                            previous_refresh[0] / "apo" / "preparation" / "features",
                        ):
                            shutil.rmtree(dead, ignore_errors=True)
                    previous_refresh[0] = directory
                    record["feature_refreshes"].append(
                        {
                            "before_step": step,
                            "sequence": hard_sequence,
                            "worker_policy": worker_policy,
                            "seconds": time.perf_counter() - refresh_started,
                            "preparation": updated_record,
                        }
                    )

                def evaluate(pseudo, **kwargs):
                    weights = {**(loss_weights or {}), **kwargs}
                    loss, derivative = worker.evaluate(pseudo, **weights)
                    if additional:
                        evaluations = [(loss, derivative)]
                        context_losses = {primary_name: float(loss)}
                        for context in additional:
                            context_pseudo = np.zeros(
                                (len(context["mask"]), 20), dtype=pseudo.dtype
                            )
                            context_pseudo[context["mask"]] = pseudo[mask]
                            local_loss, local_derivative = context["worker"].evaluate(
                                context_pseudo, **weights
                            )
                            lifted = None
                            if local_derivative is not None:
                                lifted = np.zeros_like(pseudo)
                                lifted[mask] = local_derivative[context["mask"]]
                            evaluations.append((local_loss, lifted))
                            context_losses[context["name"]] = float(local_loss)
                        loss, derivative = reduce_losses(evaluations)
                        record["context_evaluations"].append(context_losses)
                    if not w_apo:
                        return loss, derivative

                    apo_weights = {**weights, "w_inter": 0.0}
                    apo_loss, apo_derivative = apo_worker.evaluate(
                        pseudo[apo_mask], **apo_weights
                    )
                    if derivative is None or apo_derivative is None:
                        return loss + w_apo * apo_loss, None
                    total = derivative.copy()
                    total[apo_mask] += w_apo * apo_derivative
                    return loss + w_apo * apo_loss, total

                result = optimize(
                    evaluate,
                    initial,
                    mask,
                    steps=steps,
                    learning_rate=learning_rate,
                    schedule=recipe["schedule"],
                    optimizer=optimizer,
                    normalize=recipe["normalize_gradient"],
                    fixed_positions=fixed_positions,
                    before_step=refresh if refresh_features_every else None,
                )
            parameters = result.pop("parameters")
            if retention == "debug":
                np.save(output / "parameters.npy", parameters)
        sequence = restore_fixed(result["sequence"], fixed_positions)
        result["sequence"] = sequence
        if len(sequence) != int(mask.sum()) or set(sequence) - set(AA20):
            raise ValueError("Invalid hallucination sequence")
        (output / "generated.fasta").write_text(">binder\n" + sequence + "\n")
        record.update(status="completed", preparation=preparation, result=result)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["seconds"] = time.perf_counter() - started
        (output / "optimization.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
    return sequence, record
