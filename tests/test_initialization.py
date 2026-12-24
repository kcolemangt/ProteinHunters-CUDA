import json
import random
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.initialization import (
    antibody_mask,
    dna_reverse_complement,
    gumbel_soft,
    percent_x,
)

FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "percentx-reference.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES)
def test_percentx_matches_original_seeded_sequences(case):
    args = {k: v for k, v in case.items() if k != "sequence"}
    before = random.getstate()
    assert percent_x(**args) == case["sequence"]
    assert random.getstate() == before


@pytest.mark.parametrize("alphabet", ["protein", "dna", "rna"])
@pytest.mark.parametrize("seed", [7, 17, 27])
def test_gumbel_matches_the_reference(alphabet, seed):
    """Seeded, so the same inputs give the same soft sequence every run.

    Not bit-exact across architectures, though, and the name used to claim it
    was: these float32 references were recorded on x86 and arm64 reproduces
    them to about 1.4x float32 epsilon. A few ulp of tolerance is the honest
    form of "reproduces the reference"; anything that actually broke the port
    moves these values far more than that.
    """
    with np.load(FIXTURES / "gumbel-reference.npz") as reference:
        actual = gumbel_soft(reference["mask"], seed=seed, scale=0.2, alphabet=alphabet)
        np.testing.assert_allclose(
            actual, reference[f"{alphabet}_{seed}"], rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(actual.sum(-1), 1, atol=2e-7)


def test_dna_soft_complement_matches_reference():
    with np.load(FIXTURES / "gumbel-reference.npz") as reference:
        np.testing.assert_array_equal(
            dna_reverse_complement(reference["dna_7"]), reference["dna_complement"]
        )


def test_antibody_mask_keeps_framework_and_residue_numbering():
    sequence = "ARNDCQEGHILKMFPSTWYV"
    masked, fixed = antibody_mask(sequence, "2-4,7,10-12")
    assert [i for i, aa in enumerate(masked) if aa == "X"] == [1, 2, 3, 6, 9, 10, 11]
    for i, aa in fixed.items():
        assert sequence[i] == aa
    with pytest.raises(ValueError, match=r"CDR range outside sequence"):
        antibody_mask(sequence, "0-3")


def test_invalid_distributions_fail_instead_of_silent_uniform():
    with pytest.raises(ValueError, match=r"Invalid omitted amino acids"):
        gumbel_soft([True], omit="ARNDCQEGHILKMFPSTWYV")
    with pytest.raises(ValueError, match=r"Percent-X must be between 0 and 100"):
        percent_x(minimum=12, maximum=16, seed=7, percent=101)


TEST_SEQUENCE = "ACDEFGHIKLMNPQRSTVWY" * 3


def test_supplied_sequence_is_masked_not_replaced():
    out = percent_x(
        minimum=len(TEST_SEQUENCE),
        maximum=len(TEST_SEQUENCE),
        percent=20,
        seed=7,
        sequence=TEST_SEQUENCE,
    )
    assert len(out) == len(TEST_SEQUENCE)
    assert out != TEST_SEQUENCE and "X" in out

    assert all(b == "X" or a == b for a, b in zip(TEST_SEQUENCE, out))
    assert out.count("X") == round(len(TEST_SEQUENCE) * 0.2)


def test_different_supplied_sequences_give_different_starts():
    """The bug's signature: same seed, different designs, identical output."""
    other = TEST_SEQUENCE[::-1]
    args = {
        "minimum": len(TEST_SEQUENCE),
        "maximum": len(TEST_SEQUENCE),
        "percent": 20,
        "seed": 7,
    }
    assert percent_x(**args, sequence=TEST_SEQUENCE) != percent_x(
        **args, sequence=other
    )


def test_supplied_sequence_keeps_proline():
    """exclude_proline governs what is DRAWN, not what a real design may contain."""
    out = percent_x(
        minimum=len(TEST_SEQUENCE),
        maximum=len(TEST_SEQUENCE),
        percent=0,
        seed=7,
        sequence=TEST_SEQUENCE,
    )
    assert out == TEST_SEQUENCE and "P" in out


def test_supplied_sequence_full_mask_erases_everything():
    out = percent_x(
        minimum=len(TEST_SEQUENCE),
        maximum=len(TEST_SEQUENCE),
        percent=100,
        seed=7,
        sequence=TEST_SEQUENCE,
    )
    assert out == "X" * len(TEST_SEQUENCE)


def test_supplied_nucleic_sequence_masks_with_n():
    out = percent_x(
        minimum=12,
        maximum=12,
        percent=25,
        seed=3,
        alphabet="dna",
        sequence="ACGTACGTACGT",
    )
    assert out.count("N") == 3 and set(out) <= set("ACGTN")


@pytest.mark.parametrize("bad", ["", "ACDEFB", "acdef"])
def test_supplied_sequence_is_validated(bad):
    with pytest.raises(
        ValueError,
        match=r"A supplied binder sequence has residues outside the protein alphabet|A supplied binder sequence must not be empty",
    ):
        percent_x(minimum=6, maximum=6, percent=20, seed=7, sequence=bad)


def test_no_supplied_sequence_is_bit_identical_to_before():
    """The synthesised path must not move: the reference cases above pin it."""
    assert percent_x(minimum=40, maximum=40, percent=20, seed=7) == (
        "EIMXNMMNMXYCXMCFAFCNDXCYXXITWQFMCAMINXCX"
    )
