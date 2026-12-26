"""The recipe record must stay true: real evidence files, and defaults that match the code."""

import json
from pathlib import Path

import pytest

from proteinhunters.hallucination_recipes import GENERATION_DEFAULTS

ROOT = Path(__file__).resolve().parents[1]
RECORD = json.loads((ROOT / "docs" / "recipe-record.json").read_text())
STATUSES = {"default", "opt-in", "not-adopted", "untested"}


def code_mismatches(entry):
    """Names whose recorded value differs from the shipped default."""
    return [
        name
        for name, expected in entry["checks"].items()
        if GENERATION_DEFAULTS[name] != expected
    ]


def test_record_has_unique_ids_and_known_statuses():
    ids = [entry["id"] for entry in RECORD["recipes"]]
    assert len(ids) == len(set(ids))
    for entry in RECORD["recipes"]:
        assert entry["status"] in STATUSES, entry["id"]
        assert entry["setting"] and entry["note"], entry["id"]


@pytest.mark.parametrize("entry", RECORD["recipes"], ids=lambda e: e["id"])
def test_evidence_file_exists(entry):
    assert (ROOT / entry["evidence"]).is_file(), entry["evidence"]


@pytest.mark.parametrize(
    "entry",
    [e for e in RECORD["recipes"] if e["status"] == "default" and "checks" in e],
    ids=lambda e: e["id"],
)
def test_default_entries_match_the_code(entry):
    assert code_mismatches(entry) == []


def test_at_most_one_default_per_method():
    defaults = [e["method"] for e in RECORD["recipes"] if e["status"] == "default"]
    assert len(defaults) == len(set(defaults))


def test_a_wrong_default_is_reported():
    wrong = {"checks": {"hallucination_steps": 99, "cycles": 8}}
    assert code_mismatches(wrong) == ["hallucination_steps"]
