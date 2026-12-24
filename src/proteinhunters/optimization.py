"""Framework-independent sequence updates for native gradient objectives."""

import math
import time

import numpy as np

from proteinhunters.initialization import AA20
from proteinhunters.schedules import _schedule_at, _schedule_ppi_at, ppi_stage_iters
from proteinhunters.sequence_constraints import fixed_token_arrays, restore_fixed


def relaxation(logits, omit, *, soft_fraction, temperature, hard_fraction, alpha):
    x = (np.float32(alpha) * logits - omit) / np.float32(temperature)
    p = np.exp(x - x.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    hard = np.eye(20, dtype=np.float32)[p.argmax(-1)]
    pseudo = np.float32(hard_fraction) * hard + np.float32(1 - hard_fraction) * (
        np.float32(soft_fraction) * p + np.float32(1 - soft_fraction) * logits
    )
    return pseudo, p


def relaxation_gradient(
    p,
    derivative,
    *,
    soft_fraction,
    temperature,
    hard_fraction,
    alpha,
    entropy_derivative=None,
):
    coefficient = np.float32(hard_fraction + (1 - hard_fraction) * soft_fraction)
    dp = coefficient * derivative
    if entropy_derivative is not None:
        dp = dp + entropy_derivative
    return (
        np.float32(alpha / temperature) * p * (dp - (dp * p).sum(-1, keepdims=True))
        + np.float32((1 - hard_fraction) * (1 - soft_fraction)) * derivative
    )


def optimize(
    objective,
    initial,
    mask,
    *,
    steps,
    learning_rate,
    schedule,
    optimizer="sgd",
    normalize=False,
    omit="C",
    alpha=2.0,
    entropy_weight=0.0,
    pose_iterations=None,
    soft_end=None,
    ppi_soft_end=1.0,
    soft_start_lr=None,
    fixed_positions=None,
    before_step=None,
    before_endpoint=None,
):
    """Optimize explicit initial values; objective accepts pseudo and gradient=.

    This layer makes no assumptions about model recipe/conditioning. The caller
    must supply a qualified objective for the requested MSA/profile/recycle modes.
    fixed_positions maps zero-based binder positions (not global tokens) to
    identities. These override omission and are clamped in every objective call.
    before_step receives the step and current hard binder sequence, before any
    stage rescaling. Feature refresh must not reset optimizer parameters/state.
    before_endpoint receives ("initial" or "final", hard_sequence) immediately
    before scoring each endpoint at the final schedule, without observing a step.
    """
    x = np.asarray(initial, dtype=np.float32).copy()
    mask = np.asarray(mask, dtype=bool)
    if (
        x.ndim != 2
        or x.shape[1] != 20
        or mask.shape != x.shape[:1]
        or not mask.any()
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Finite token-by-20 initial values and nonempty design mask required"
        )
    if (
        type(steps) is not int
        or steps < 1
        or schedule not in ("boltzdesign", "boltzdesign_ppi")
    ):
        raise ValueError("Positive steps and explicit supported schedule required")
    if optimizer not in ("sgd", "adam"):
        raise ValueError("Unknown sequence optimizer")
    if soft_start_lr is not None and (
        schedule != "boltzdesign_ppi"
        or isinstance(soft_start_lr, (bool, np.bool_))
        or not math.isfinite(soft_start_lr)
        or soft_start_lr <= 0
    ):
        raise ValueError(
            "soft_start_lr requires a positive finite rate and boltzdesign_ppi schedule"
        )
    if (
        not all(math.isfinite(v) for v in (learning_rate, alpha, entropy_weight))
        or learning_rate <= 0
        or alpha <= 0
    ):
        raise ValueError("Invalid optimizer constants")
    omitted = set(omit.replace(",", "").upper())
    if omitted - set(AA20) or len(omitted) == 20:
        raise ValueError("Invalid omitted residues")
    penalty = np.asarray([1e10 if aa in omitted else 0 for aa in AA20], np.float32)
    fixed_positions = dict(fixed_positions or {})
    fixed_mask, fixed_values = fixed_token_arrays(mask, fixed_positions)
    active = mask & ~fixed_mask
    if not active.any():
        raise ValueError("At least one unfixed design position required")
    initial = x.copy()
    first_moment = np.zeros_like(x)
    second_moment = np.zeros_like(x)
    count = 0
    history = []

    def parameters(i):
        if schedule == "boltzdesign_ppi":
            values = _schedule_ppi_at(i, steps, ppi_soft_end)
            if soft_start_lr is None:
                return values
            soft, temperature, hard, scale, transition = values
            soft_steps = ppi_stage_iters(steps)[0]
            if i < soft_steps:
                fraction = i / max(1, soft_steps - 1)
                soft_rate = (1 - fraction) * soft_start_lr + fraction * learning_rate
                scale *= soft_rate / learning_rate
            return soft, temperature, hard, scale, transition
        return (
            *_schedule_at(
                i, steps if pose_iterations is None else pose_iterations, soft_end
            ),
            False,
        )

    def evaluate(values, i, gradient):
        so, temp, hard, _, _ = parameters(i)
        pseudo, p = relaxation(
            values,
            penalty,
            soft_fraction=so,
            temperature=temp,
            hard_fraction=hard,
            alpha=alpha,
        )
        if fixed_positions:
            pseudo = np.where(fixed_mask[:, None], fixed_values, pseudo)
            p = np.where(fixed_mask[:, None], fixed_values, p)
        loss, dp = objective(pseudo, gradient=gradient)
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite sequence objective")
        ep = None
        if entropy_weight:
            clipped = np.clip(p, 1e-8, 1.0)
            loss += float(
                np.float32(entropy_weight)
                * (-(clipped * np.log(clipped)).sum(-1))[mask].mean()
            )
            ep = (
                -np.float32(entropy_weight / mask.sum())
                * (np.log(clipped) + 1)
                * mask[:, None]
                * ((p > 1e-8) & (p < 1))
            )
        if not gradient:
            return loss, None
        dp = np.asarray(dp, dtype=np.float32)
        if dp.shape != x.shape or not np.isfinite(dp).all():
            raise FloatingPointError("Invalid sequence gradient")
        return loss, relaxation_gradient(
            p,
            dp,
            soft_fraction=so,
            temperature=temp,
            hard_fraction=hard,
            alpha=alpha,
            entropy_derivative=ep,
        )

    for i in range(steps):
        started = time.perf_counter()
        if before_step is not None:
            hard_sequence = "".join(
                AA20[index]
                for index in (np.float32(alpha) * x[mask] - penalty).argmax(-1)
            )
            before_step(i, restore_fixed(hard_sequence, fixed_positions))
        soft_fraction, temperature, hard_fraction, lr_scale, rescale = parameters(i)
        if rescale:
            x *= np.float32(alpha)
            first_moment.fill(0)
            second_moment.fill(0)
            count = 0
        loss, g = evaluate(x, i, True)
        g = np.where(active[:, None], g, np.float32(0))
        if normalize:
            g = np.where(penalty > 0, np.float32(0), g)
        norm = float(np.linalg.norm(g))
        if not math.isfinite(norm) or (i == 0 and norm == 0):
            raise FloatingPointError("Nonfinite or dead initial sequence gradient")
        if normalize:
            effective = np.sum(np.sum(g * g, axis=-1) > 0)
            g *= np.float32(np.sqrt(effective) / (norm + 1e-7))
        rate = np.float32(learning_rate * lr_scale)
        if optimizer == "adam":
            count += 1
            first_moment = np.float32(0.9) * first_moment + np.float32(0.1) * g
            second_moment = np.float32(0.999) * second_moment + np.float32(0.001) * (
                g * g
            )
            mu = first_moment / np.float32(1 - 0.9**count)
            nu = second_moment / np.float32(1 - 0.999**count)
            update = rate * mu / (np.sqrt(nu) + np.float32(1e-8))
        else:
            update = rate * g
        x -= update
        history.append(
            {
                "step": i,
                "loss": float(loss),
                "soft_fraction": float(soft_fraction),
                "temperature": float(temperature),
                "hard_fraction": float(hard_fraction),
                "rescaled_logits": bool(rescale),
                "gradient_norm": norm,
                "learning_rate": float(rate),
                "seconds": time.perf_counter() - started,
            }
        )

    def score_endpoint(label, values):
        if before_endpoint is not None:
            hard_sequence = "".join(
                AA20[index]
                for index in (np.float32(alpha) * values[mask] - penalty).argmax(-1)
            )
            before_endpoint(label, restore_fixed(hard_sequence, fixed_positions))
        return evaluate(values, steps - 1, False)[0]

    before = score_endpoint("initial", initial)
    after = score_endpoint("final", x)
    sequence = "".join(
        AA20[i] for i in (np.float32(alpha) * x[mask] - penalty).argmax(-1)
    )
    sequence = restore_fixed(sequence, fixed_positions)
    return {
        "sequence": sequence,
        "parameters": x,
        "history": history,
        "fixed_positions": fixed_positions,
        "initial_loss_at_final_schedule": float(before),
        "final_loss_at_final_schedule": float(after),
        "loss_delta": float(after - before),
    }
