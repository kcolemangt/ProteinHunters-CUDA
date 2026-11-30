"""A benefit comparison must preserve pairing and scaffold-level uncertainty."""

import pytest

from tools.report_all_designer_msa import CONTEXTS, SEEDS, paired_statistics


def pairs(differences):
    return [
        {
            "control": context,
            "seed": seed,
            "single": 0.3,
            "framework": 0.3 + differences[i],
        }
        for i, context in enumerate(CONTEXTS)
        for seed in SEEDS
    ]


def test_uniform_paired_improvement_and_reversed_direction():
    result = paired_statistics(pairs([0.1, 0.1, 0.1]))
    assert result["framework_minus_single_mean"] == pytest.approx(0.1)
    assert result["hierarchical_bootstrap_95_interval"] == pytest.approx([0.1, 0.1])
    assert result["framework_higher_pairs"] == 9
    assert result["positive_context_means"] == 3
    result = paired_statistics(pairs([-0.1, -0.1, -0.1]))
    assert result["framework_lower_pairs"] == 9
    assert result["mean_direction"] == "lower"


def test_mixed_contexts_are_not_reported_as_universal_benefit():
    result = paired_statistics(pairs([-0.2, 0.1, 0.1]))
    assert result["framework_minus_single_mean"] == pytest.approx(0)
    assert result["positive_context_means"] == 2
    low, high = result["hierarchical_bootstrap_95_interval"]
    assert low < 0 < high


def test_missing_or_duplicated_pairs_cannot_be_dropped_silently():
    rows = pairs([0, 0, 0])
    for malformed in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError, match="Complete, unique"):
            paired_statistics(malformed)
    result = paired_statistics(rows)
    assert result["tied_pairs"] == 9
    assert result["mean_direction"] == "unchanged"
