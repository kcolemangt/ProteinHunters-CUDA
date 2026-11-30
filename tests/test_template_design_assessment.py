"""Design arms must receive the same assessor evidence in either protocol."""

import copy

import pytest

from tools.assess_framework_design import assessment_job
from tools.report_framework_template_design import summarize


def fixture():
    return {
        "name": "test",
        "sequence": "ACDEFG",
        "target": "GGG",
        "target_msa": ">query\nGGG\n>hit\nGGG\n",
        "unpaired_msa": ">query\nACDEFG\n>hit\nAC--FG\n",
        "framework_template": {
            "entry": {
                "mmcif": "framework-only",
                "queryIndices": [0, 1, 4, 5],
                "templateIndices": [0, 1, 2, 3],
            }
        },
    }


def test_template_assessment_has_no_binder_msa_and_preserves_target_evidence():
    case = fixture()
    before = copy.deepcopy(case)
    msa = assessment_job(case, "msa")
    template = assessment_job(case, "template")
    assert template["sequences"][0]["protein"]["unpairedMsa"] == ""
    assert template["sequences"][0]["protein"]["templates"] == [
        case["framework_template"]["entry"]
    ]
    assert not msa["sequences"][0]["protein"]["templates"]
    assert msa["sequences"][0]["protein"]["unpairedMsa"] == case["unpaired_msa"]
    assert msa["sequences"][1:] == template["sequences"][1:]
    assert case == before


def test_cdr_query_changes_cannot_change_framework_template_evidence():
    a = fixture()
    b = {**a, "sequence": "ACWWFG"}
    first, second = [
        assessment_job(case, "template")["sequences"][0]["protein"] for case in (a, b)
    ]
    assert first["sequence"] != second["sequence"]
    assert first["templates"] == second["templates"]
    assert first["unpairedMsa"] == second["unpairedMsa"] == ""


def score_row(iptm, ipsae):
    return {
        "assessments": {
            "msa": {
                "metrics": {
                    "iptm": iptm,
                    "ipsae": ipsae,
                    "binder_plddt": 0.9,
                    "apo_binder_plddt": 0.9,
                },
                "numeric_screen_passed": False,
            }
        },
        "campaign_seconds": 10,
        "design_model_iptm": 0.8,
        "generation_accepted_unique_sequences": 0,
        "generation_winner_exported": False,
    }


def test_threshold_counts_use_strict_inequalities_and_require_both_metrics():
    rows = [score_row(0.7, 0.6), score_row(0.71, 0.61), score_row(0.8, 0.5)]
    result = summarize(rows, "msa")
    assert result["af3_iptm_gt_0_7"] == 2
    assert result["af3_ipsae_gt_0_6"] == 1
    assert result["af3_both_thresholds"] == 1
    assert result["generation_exported_run_winners"] == 0


def test_missing_evidence_cannot_be_counted_as_a_failed_design():
    with pytest.raises(ValueError, match="Finite assessment"):
        summarize([score_row(0.8, float("nan"))], "msa")


def test_assessment_pass_cannot_relabel_a_rejected_generation_as_an_export():
    rejected, exported = score_row(0.9, 0.9), score_row(0.9, 0.9)
    for row in (rejected, exported):
        row["assessments"]["msa"]["numeric_screen_passed"] = True
    exported["generation_winner_exported"] = True
    result = summarize([rejected, exported], "msa")
    assert result["af3_numeric_screen_passes"] == 2
    assert result["generation_exported_run_winners"] == 1
    assert result["exported_and_af3_numeric_screen_passes"] == 1
