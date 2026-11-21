import json
from pathlib import Path

import pytest

from proteinhunters.schedules import _schedule_at, _schedule_ppi_at, ppi_stage_iters


@pytest.mark.parametrize(
    "case", json.loads((Path(__file__).parent / "fixtures/schedules.json").read_text())
)
def test_frozen_reference_schedules(case):
    budget = case["budget"]
    assert list(ppi_stage_iters(budget)) == case["stages"]
    assert [list(_schedule_ppi_at(i, budget)) for i in range(budget)] == case["ppi"]
    assert [list(_schedule_at(i, budget)) for i in range(budget)] == case["pose"]
