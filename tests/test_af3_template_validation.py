"""A validation-template comparison must not also change sequence/MSA evidence."""

import copy

import pytest

from tools.benchmark_af3_template_validation import without_template


def job():
    return {
        "modelSeeds": [111],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "ACDE",
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [
                        {
                            "mmcif": "framework",
                            "queryIndices": [0, 3],
                            "templateIndices": [0, 1],
                        }
                    ],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": "GGG",
                    "unpairedMsa": ">q\nGGG\n>hit\nGGG\n",
                    "templates": [],
                }
            },
        ],
    }


def test_only_binder_template_changes_not_query_target_or_msa():
    original = job()
    before = copy.deepcopy(original)
    out = without_template(original)
    assert original == before
    assert out["sequences"][0]["protein"]["templates"] == []
    out["sequences"][0]["protein"]["templates"] = before["sequences"][0]["protein"][
        "templates"
    ]
    assert out == original


@pytest.mark.parametrize("field", ["unpairedMsa", "pairedMsa"])
def test_antibody_msa_cannot_silently_confound_the_ablation(field):
    original = job()
    original["sequences"][0]["protein"][field] = ">query\nACDE\n>homolog\nACDE\n"
    with pytest.raises(ValueError, match="MSA-free antibody"):
        without_template(original)
