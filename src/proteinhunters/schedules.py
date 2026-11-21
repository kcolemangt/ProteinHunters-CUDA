"Process and validate the requested data."

BD_ALPHA = 2.0

BD_SOFT0, BD_SOFT1 = 0.0, 0.8

BD_TEMP0, BD_TEMP1 = 1.0, 1.0

BD_HARD0, BD_HARD1 = 0.0, 0.0

BD_STEP0, BD_STEP1 = 1.0, 1.0

BD_PPI_SOFT_ITERS, BD_PPI_TEMP_ITERS, BD_PPI_HARD_ITERS = 75, 45, 5

BD_PPI_E_SOFT = 1.0

BD_PPI_MIN_TEMP = 0.01

BD_PPI_HELIX = (-0.3, 0.0)


def _anneal(i, iters, s, e, quadratic=False):
    """boltzdesign_utils' interpolation, on a Python float.

    The schedule is a function of the step index only, so it is computed in
    Python and handed to the traced function as a scalar. `iters` is the curve
    length, NOT a budget -- shortening it compresses the anneal rather than
    truncating it, which is the whole reason a 10-step pose stage works.
    """
    if iters <= 0:
        return float(e)
    f = float(i) / float(iters)
    if quadratic:
        return float(e + (s - e) * (1.0 - f) ** 2)
    return float(s + (e - s) * f)


def ppi_stage_iters(budget):
    """Split `budget` steps over the three stages in upstream's proportions.

    At budget 125 this returns exactly (75, 45, 5). Below that the SHAPE is
    preserved rather than the step count, which is the point of a step sweep:
    a 25-step run should be upstream's curve at lower resolution, not its
    first 25 steps. Stage 3 is kept at >=1 whenever the budget allows, since
    it is what makes the handed-off sequence discrete.
    """
    b = max(int(budget), 1)
    if b >= BD_PPI_SOFT_ITERS + BD_PPI_TEMP_ITERS + BD_PPI_HARD_ITERS:
        extra = b - (BD_PPI_SOFT_ITERS + BD_PPI_TEMP_ITERS + BD_PPI_HARD_ITERS)
        return (BD_PPI_SOFT_ITERS + extra, BD_PPI_TEMP_ITERS, BD_PPI_HARD_ITERS)
    total = BD_PPI_SOFT_ITERS + BD_PPI_TEMP_ITERS + BD_PPI_HARD_ITERS
    n_hard = 1 if b >= 3 else 0
    n_temp = max(int(round(b * BD_PPI_TEMP_ITERS / total)), 1 if b >= 2 else 0)
    n_soft = b - n_temp - n_hard
    if n_soft < 1:
        n_soft, n_temp, n_hard = max(b - 1, 1), min(1, max(b - 1, 0)), 0
    return (n_soft, n_temp, n_hard)


def _schedule_ppi_at(i, budget, e_soft=BD_PPI_E_SOFT):
    """(soft, temp, hard, lr_scale, alpha_now) at step i of the 3-stage run.

    alpha_now is True on the FIRST step of stage 2, where upstream rescales
    the logits by alpha before the temperature anneal begins.
    """
    n_soft, n_temp, n_hard = ppi_stage_iters(budget)
    if i < n_soft:
        soft = _anneal(i, n_soft, BD_SOFT0, e_soft)
        temp, hard, first_temp = 1.0, 0.0, False
    elif i < n_soft + n_temp:
        j = i - n_soft
        soft, hard = 1.0, 0.0
        temp = _anneal(j, n_temp, 1.0, BD_PPI_MIN_TEMP, quadratic=True)
        first_temp = j == 0
    else:
        soft, hard, temp, first_temp = 1.0, 1.0, BD_PPI_MIN_TEMP, False

    lr_scale = (1.0 - soft) + soft * temp
    return soft, temp, hard, lr_scale, first_temp


def _schedule_at(i, iters, soft_end=None):
    """Stage-1 (pose) values of soft/temp/hard/step at step i, and lr_scale."""
    soft = _anneal(
        i, iters, BD_SOFT0, BD_SOFT1 if soft_end is None else float(soft_end)
    )
    temp = _anneal(i, iters, BD_TEMP0, BD_TEMP1, quadratic=True)
    hard = _anneal(i, iters, BD_HARD0, BD_HARD1)
    step = _anneal(i, iters, BD_STEP0, BD_STEP1)

    lr_scale = step * ((1.0 - soft) + soft * temp)
    return soft, temp, hard, lr_scale
