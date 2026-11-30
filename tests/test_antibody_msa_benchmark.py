"""Check that panel construction and assessment do not confound MSA comparisons."""

import json
from pathlib import Path

import numpy as np

from proteinhunters.framework_msa import aligned_records
from tools.assess_framework_design import selected_cases
from tools.audit_vhh_controls import validate_regions
from tools.prepare_antibody_msa import search_alignment


def test_scfv_homologs_are_interleaved_unpaired_and_linker_columns_are_empty(tmp_path):
    class Search:
        def fetch(self, sequence, output):
            return f">query\n{sequence}\n>one\n{sequence}\n>two\n{sequence}\n", {
                "rows": 3
            }

    case = {
        "sequence": "ACDGGEFG",
        "annotation": {
            "domains": [{"start": 0, "end": 3}, {"start": 5, "end": 8}],
            "regions": {"framework": [0, 2, 5, 7]},
        },
    }
    search_alignment(case, Search(), tmp_path, max_rows=5)
    full = aligned_records(case["alignments"]["full"], case["sequence"])
    assert [row for _, row in full[1:]] == ["ACD-----", "-----EFG"] * 2
    fw = aligned_records(case["alignments"]["framework"], case["sequence"])
    assert [row for _, row in fw[1:]] == ["A-D-----", "-----E-G"] * 2


def test_both_design_arms_receive_identical_assessment_homologs():
    parent = {
        "name": "parent",
        "sequence": "ACDE",
        "reference": {"pdb": "known"},
        "alignments": {"framework": ">query\nACDE\n>homolog\nA--E\n"},
    }
    reports = [
        {
            "all_complete": True,
            "cases": [
                {
                    "case": "single-s7",
                    "control": "parent",
                    "mode": "single",
                    "model": "alphafold3",
                    "seed": 7,
                    "best_sequence": "AWWE",
                    "best_iptm": 0.2,
                    "accepted_unique_sequences": 0,
                },
                {
                    "case": "framework-s7",
                    "control": "parent",
                    "mode": "framework",
                    "model": "alphafold3",
                    "seed": 7,
                    "best_sequence": "AGGE",
                    "best_iptm": 0.8,
                    "accepted_unique_sequences": 0,
                },
            ],
        }
    ]
    cases = selected_cases({"controls": [parent]}, reports)
    assert len(cases) == 3  # Two winners and an unchanged parent control.
    for case in cases:
        rows = aligned_records(case["unpaired_msa"], case["sequence"])
        assert rows[1:] == [[">homolog", "A--E"]]
        assert "reference" not in case


def test_frozen_panel_contains_ten_distinct_experimental_sequences():
    path = Path(__file__).resolve().parents[1] / "examples/antibody-msa-controls.json"
    cases = json.loads(path.read_text())["controls"]
    assert len(cases) == len({case["sequence"] for case in cases}) == 10
    assert sum(case["category"] == "vhh" for case in cases) == 5
    assert sum(case["category"] == "scfv" for case in cases) == 5
    for case in cases:
        validate_regions(case)
        domains = case["annotation"]["domains"]
        assert len(domains) == (1 if case["category"] == "vhh" else 2)
        reference = case["reference"]
        assert len(reference["indices"]) == len(set(reference["indices"]))
        assert np.asarray(reference["ca"]).shape == (len(reference["indices"]), 3)
        assert np.isfinite(reference["ca"]).all()
