import numpy as np
import pytest

from proteinhunters.design_features import FeatureArchive, prepare_design_features


def source(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    packed = np.array([0x10302, 0x10405, 21, 0x10607], dtype="<i4")
    other = np.array([0.2, 0.3], dtype="<f4")

    asym = np.array([1, 2], dtype="<i4")
    (path / "model.bin").write_bytes(
        packed.tobytes() + other.tobytes() + asym.tobytes()
    )
    (path / "model.idx").write_text(
        "m batch.tokens 2\nm batch.sequences 2\nm batch.numMsa 2\ni batch.msaPacked 0 4\nt batch.deletionMean 4 2\nt untouched 4 2\ni batch.features.asymId 6 2\n"
    )
    return path


def test_padding_deletion_policy_masks_and_unmodified_source(tmp_path):
    path = source(tmp_path)
    originals = {p.name: p.read_bytes() for p in path.iterdir()}
    out = tmp_path / "prepared"
    record = prepare_design_features(
        path,
        out,
        design_mask=[1, 0],
        target_mask=[0, 1],
        msa_rows=32,
        zero_deletions=True,
    )
    result = FeatureArchive(out)
    assert result.metadata("batch.sequences") == 32
    rows = result.tensor("batch.msaPacked", "i", 64).reshape(32, 2)
    np.testing.assert_array_equal(rows[:2], [[0x10002, 0x10005], [21, 0x10007]])
    np.testing.assert_array_equal(rows[2:], 0)
    np.testing.assert_array_equal(result.tensor("batch.deletionMean", "t", 2), 0)
    np.testing.assert_array_equal(
        result.tensor("untouched", "t", 2), np.array([0.2, 0.3], dtype="<f4")
    )
    assert record["masked_padding_rows"] == 30
    assert originals == {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(FileExistsError):
        prepare_design_features(
            path, out, design_mask=[1, 0], target_mask=[0, 1], msa_rows=32
        )


@pytest.mark.parametrize(
    "design,target,rows",
    [([1, 0], [0, 1], 1), ([1, 1], [0, 1], 2), ([0, 0], [0, 1], 2), ([1, 0], [0], 2)],
)
def test_invalid_preparation_never_creates_output(tmp_path, design, target, rows):
    path = source(tmp_path)
    out = tmp_path / "prepared"
    with pytest.raises(
        ValueError,
        match=r"Binary design/target masks must match tokens|Design and target masks overlap|Nonempty binary design/target masks must match tokens|Prepared MSA pool exceeds requested depth; select rows explicitly first",
    ):
        prepare_design_features(
            path, out, design_mask=design, target_mask=target, msa_rows=rows
        )
    assert not out.exists()


def test_corrupt_tensor_offsets_fail(tmp_path):
    path = source(tmp_path)
    (path / "model.idx").write_text("i outside 8 1\n")
    with pytest.raises(ValueError, match="bounds"):
        FeatureArchive(path)


def test_query_dedup_preserves_other_rows_and_order(tmp_path):
    from proteinhunters.design_features import remove_duplicate_query_rows

    a = FeatureArchive(source(tmp_path))
    query = np.array([0x10001, 0x10002], dtype="<i4")
    other = np.array([21, 0x10003], dtype="<i4")
    a.entries["batch.msaPacked"] = (
        "i",
        np.stack([query, query, other, other, query]).ravel(),
    )
    a.entries["batch.sequences"] = ("m", 5)
    a.entries["batch.pairedRows"] = ("m", 1)
    assert remove_duplicate_query_rows(a) == 2
    np.testing.assert_array_equal(
        a.tensor("batch.msaPacked", "i", 6).reshape(3, 2), [query, other, other]
    )
    assert remove_duplicate_query_rows(a) == 0
    a.entries["batch.pairedRows"] = ("m", 2)
    with pytest.raises(ValueError, match="paired"):
        remove_duplicate_query_rows(a)


def test_a_padded_query_copy_is_a_duplicate_even_though_it_differs(tmp_path):
    "chai-1 pads the tokens outside a row's own chain instead of repeating them."
    from proteinhunters.design_features import remove_duplicate_query_rows

    a = FeatureArchive(source(tmp_path))
    query = np.array([0x10001, 0x10002], dtype="<i4")
    padded = np.array([31, 0x10002], dtype="<i4")
    homolog = np.array([31, 0x10003], dtype="<i4")
    a.entries["batch.msaPacked"] = ("i", np.stack([query, padded, homolog]).ravel())
    a.entries["batch.sequences"] = ("m", 3)
    a.entries["batch.pairedRows"] = ("m", 1)
    assert remove_duplicate_query_rows(a) == 1
    np.testing.assert_array_equal(
        a.tensor("batch.msaPacked", "i", 4).reshape(2, 2), [query, homolog]
    )


def test_a_homolog_is_never_removed_as_a_query_copy(tmp_path):
    """The rule needs at least one chain matching row zero EXACTLY, so a row that merely
    pads one chain and differs in the other stays."""
    from proteinhunters.design_features import remove_duplicate_query_rows

    a = FeatureArchive(source(tmp_path))
    query = np.array([0x10001, 0x10002], dtype="<i4")
    gapped = np.array([31, 31], dtype="<i4")
    a.entries["batch.msaPacked"] = ("i", np.stack([query, gapped]).ravel())
    a.entries["batch.sequences"] = ("m", 2)
    a.entries["batch.pairedRows"] = ("m", 1)
    assert remove_duplicate_query_rows(a) == 0
