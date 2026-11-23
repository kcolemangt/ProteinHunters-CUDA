import json
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.initialization import design_distribution

ROOT = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "case", json.loads((ROOT / "design_initialization.json").read_text())["cases"]
)
def test_initialization_matches_frozen_original(case):
    with np.load(ROOT / "design_initialization.npz") as data:
        actual = design_distribution(
            data["mask"], **{k: v for k, v in case.items() if k != "case_id"}
        )
        # These float32 references were recorded on x86. Bit-exact equality is
        # not a property float arithmetic has across architectures: on arm64 the
        # same computation differs by up to 1.7e-07 relative, which is about
        # 1.4x float32 epsilon and is last-ulp rounding, not a different answer.
        # The claim this test makes is that the port reproduces the original,
        # and a tolerance of a few ulp states exactly that - a real porting
        # error is orders of magnitude larger than this and still caught.
        np.testing.assert_allclose(actual, data[case["case_id"]], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": -1},
        {"scale": float("nan")},
        {"seed": -1},
        {"mode": "missing"},
        {"omit": "ARNDCQEGHILKMFPSTWYV"},
    ],
)
def test_invalid_initialization_fails(kwargs):
    with pytest.raises(
        ValueError,
        match=r"Invalid design initialization mode or scale|Invalid omitted amino acids|Nonnegative integer seed required",
    ):
        design_distribution([True, False], **kwargs)
