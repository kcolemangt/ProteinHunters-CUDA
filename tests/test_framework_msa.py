"""Framework evidence must never become stale conditioning on designed CDRs."""

import copy

import pytest

from proteinhunters.framework_msa import (
    aligned_records,
    framework_alignment,
    refresh_query,
)
from proteinhunters.job_spec import build
from proteinhunters.workflows.generate import binder_job, validate_input

SOURCE = ">parent\nACDEFG\n>hit1\nACdNEFG\n>hit2\nAC-EYG\n"


def test_homolog_cdrs_are_gapped_and_insertions_removed():
    msa = framework_alignment(SOURCE, "ACDEFG", [0, 1, 4, 5])
    rows = aligned_records(msa, "ACDEFG")
    assert rows == [[">query", "ACDEFG"], [">hit1", "AC--FG"], [">hit2", "AC--YG"]]
    assert refresh_query(msa, "ACDEFG", "ACXXFG").startswith(">query\nACXXFG\n")


def test_query_refresh_keeps_every_homolog_fixed():
    msa = framework_alignment(SOURCE, "ACDEFG", [0, 1, 4, 5])
    updated = refresh_query(msa, "ACDEFG", "ACWWFG")
    assert updated.splitlines()[2:] == msa.splitlines()[2:]
    with pytest.raises(ValueError, match="homolog MSA information"):
        refresh_query(msa, "ACDEFG", "GCDEFG")
    with pytest.raises(ValueError, match="length change"):
        refresh_query(msa, "ACDEFG", "ACDEF")


def test_candidate_and_apo_jobs_preserve_alignment_without_mutating_template():
    job = build(binder_sequence="ACDEFG", targets=["GGG"])
    msa = framework_alignment(SOURCE, "ACDEFG", [0, 1, 4, 5])
    job["sequences"][0]["protein"]["unpairedMsa"] = msa
    original = copy.deepcopy(job)
    updated = binder_job(job, "ACWWFG")
    assert job == original
    assert updated["sequences"][1:] == job["sequences"][1:]
    assert updated["sequences"][0]["protein"]["unpairedMsa"].startswith(
        ">query\nACWWFG\n"
    )
    apo = {**job, "sequences": job["sequences"][:1]}
    assert binder_job(apo, "ACWWFG")["sequences"][0] == updated["sequences"][0]


def test_general_rich_binder_msas_remain_rejected():
    job = build(binder_sequence="ACDEFG", targets=["GGG"])
    job["sequences"][0]["protein"]["unpairedMsa"] = SOURCE
    with pytest.raises(ValueError, match="Binder MSA updates"):
        validate_input(job)
    with pytest.raises(ValueError, match="homolog MSA information"):
        binder_job(job, "ACWWFG")


@pytest.mark.parametrize("positions", [[], [-1], [6]])
def test_invalid_framework_mask_rejected(positions):
    with pytest.raises(ValueError, match="Framework positions"):
        framework_alignment(SOURCE, "ACDEFG", positions)


def test_empty_framework_evidence_is_rejected():
    with pytest.raises(ValueError, match="at least one homolog"):
        framework_alignment(">q\nACDEFG\n", "ACDEFG", [0, 1])
    with pytest.raises(ValueError, match="no homolog framework coverage"):
        framework_alignment(">q\nACDEFG\n>h\n--DE--\n", "ACDEFG", [0, 1])
