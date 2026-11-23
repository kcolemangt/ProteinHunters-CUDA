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
        np.testing.assert_array_equal(actual, data[case["case_id"]])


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
