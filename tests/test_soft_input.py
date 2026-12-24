import pytest

from proteinhunters.soft_input import serialize


def test_roundtrip_and_fixed_mask():
    import numpy as np

    from proteinhunters.initialization import gumbel_soft

    p = gumbel_soft([True, False], seed=7)
    text = serialize(p, [True, False], 2)
    rows = [line.split() for line in text.splitlines()[1:]]
    assert [int(row[0]) for row in rows] == [1, 0]
    assert np.array_equal(np.asarray([row[1:] for row in rows], np.float32), p)


@pytest.mark.parametrize(
    "rows,mask,length",
    [
        ([[1.0] * 20], [1], 1),
        ([[0.05] * 20], [2], 1),
        ([[0.05] * 20], [1], 2),
        ([[float("nan")] + [0.05] * 19], [1], 1),
        ([[0.05] * 19], [1], 1),
    ],
)
def test_invalid_payload_rejected(rows, mask, length):
    with pytest.raises(
        ValueError,
        match=r"Expected 20 normalized amino-acid probabilities per residue|Soft input must match the binder length|Soft mask must be binary",
    ):
        serialize(rows, mask, length)
