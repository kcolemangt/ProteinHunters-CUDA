"""Benchmark reporting must preserve pairing, deduplicate samples and check gates."""

import json

import pytest

from proteinhunters.initialization import antibody_mask, cdr_positions
from tools.benchmark_cdr_percentx import CDRS, paired_difference, summarize_run
from tools.report_cdr_percentx import load_runs, screening
from tools.validate_gpu import PDL1, VHH


def test_paired_summary_uses_run_seeds_and_preserves_direction():
    result = paired_difference({7: 0.1, 11: 0.2}, {11: 0.1, 7: 0.4})
    assert result["seeds"] == 2
    assert result["mean_high_minus_low"] == pytest.approx(0.1)
    assert result["high_wins"] == result["low_wins"] == 1
    assert result["bootstrap_95_interval"] == pytest.approx([-0.1, 0.3])


def test_unpaired_or_missing_seeds_cannot_be_compared():
    with pytest.raises(ValueError, match="same nonempty seed set"):
        paired_difference({7: 0.1}, {11: 0.2})


def run_fixture(tmp_path, sequence):
    candidate = {"seq": sequence, "iptm": 0.9, "plddt": 0.95, "ipsae": 0.8}
    (tmp_path / "campaign").mkdir()
    (tmp_path / "campaign/performance.json").write_text(
        json.dumps({"cycles_detail": [{"candidates": [candidate, candidate]}]})
    )
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "all_complete": True,
                "accepted": 0,
                "unique_accepted_sequences": 0,
                "target_components_unchanged_sha256": "target",
            }
        )
    )


def test_repeated_samples_do_not_inflate_sequence_diversity_or_acceptance(tmp_path):
    run_fixture(tmp_path, VHH)
    result = summarize_run(tmp_path, 25)
    assert result["candidates"] == 2 and result["unique_sequences"] == 1
    assert result["best_iptm"] == 0.9
    assert result["accepted_unique_sequences"] == 0 and not result["any_accepted"]


@pytest.mark.parametrize("region", ["framework", "protected_cdr"])
def test_mutated_protected_residue_invalidates_benchmark(tmp_path, region):
    _, fixed = antibody_mask(VHH, CDRS, 25)
    cdr = cdr_positions(CDRS, len(VHH))
    position = 0 if region == "framework" else min(set(fixed) & cdr)
    sequence = list(VHH)
    sequence[position] = "G" if VHH[position] != "G" else "A"
    run_fixture(tmp_path, "".join(sequence))
    with pytest.raises(ValueError, match="protected framework/CDR identity"):
        summarize_run(tmp_path, 25)


def test_independent_screen_requires_stability_and_not_only_iptm():
    metrics = {
        "iptm": 0.9,
        "complex_plddt": 0.9,
        "apo_binder_plddt": 0.9,
        "binder_apo_holo_rmsd_angstrom": 2.4,
        "radius_of_gyration": {"rg_angstrom": 15},
    }
    assert screening(metrics, "GGGGGGGGGG")
    metrics["binder_apo_holo_rmsd_angstrom"] = 2.5
    assert not screening(metrics, "GGGGGGGGGG")


def test_duplicate_seed_arm_cannot_replace_a_missing_run(tmp_path):
    report = {
        "all_complete": True,
        "source_unchanged": True,
        "parent": VHH,
        "target": PDL1,
        "cdr_positions": CDRS,
        "seeds": [7, 11],
        "percents": [25, 100],
        "cycles": 8,
        "mpnn_samples": 2,
        "source_sha256": "source",
        "native_abmpnn_sha256": "weights",
        "model": "boltz2",
        "cases": [
            {"seed": seed, "percent": percent, "complete": True}
            for seed in [7, 11]
            for percent in [25, 100]
        ],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert len(load_runs([tmp_path])) == 1
    report["cases"][-1] = report["cases"][0]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Missing, duplicate or failed"):
        load_runs([tmp_path])
