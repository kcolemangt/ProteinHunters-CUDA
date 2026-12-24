"""The cf-mpnn native redesign path: which blob it picks, and when it declines."""

from pathlib import Path

import pytest

from proteinhunters.mpnn_native import MpnnNativeSession
from proteinhunters.redesign import CHECKPOINTS, redesign


def backbone(path):
    """A three-residue poly-glycine chain A, enough for redesign()'s preparation."""
    lines, serial = [], 1
    for i in range(1, 4):
        for atom, x in (("N", 0.0), ("CA", 1.5), ("C", 3.0), ("O", 4.0)):
            lines.append(
                f"ATOM  {serial:5d}  {atom:<3s} GLY A{i:4d}    "
                f"{x + 4 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00"
            )
            serial += 1
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def entrypoint_tree(tmp_path):
    entry = tmp_path / "run.py"
    entry.write_text("x")
    params = tmp_path / "model_params"
    params.mkdir()
    for _, name in CHECKPOINTS.values():
        (params / name).write_text("w")
    return entry


class Native:
    def __init__(self, weights_dir, sequences):
        self.weights_dir = weights_dir
        self.binary = "cf-mpnn"
        self.weights = str(weights_dir)
        self.sequences = sequences
        self.calls = []

    ARCHITECTURES = MpnnNativeSession.ARCHITECTURES
    BLOB_OVERRIDES = MpnnNativeSession.BLOB_OVERRIDES
    NA_CHECKPOINT = MpnnNativeSession.NA_CHECKPOINT
    _checkpoint = MpnnNativeSession._checkpoint
    blob_name = MpnnNativeSession.blob_name
    supports = MpnnNativeSession.supports

    def design(self, pdb, **kw):
        self.calls.append(kw)
        return list(self.sequences)


@pytest.mark.parametrize(
    "model_type,blob",
    [
        ("soluble_mpnn", "solublempnn_v_48_020.bin"),
        ("protein_mpnn", "proteinmpnn_v_48_020.bin"),
        ("abmpnn", "abmpnn.bin"),
        ("ligand_mpnn", "ligandmpnn_v_32_010_25.bin"),
    ],
)
def test_the_blob_follows_the_checkpoint_not_the_architecture(
    tmp_path, model_type, blob
):
    """abmpnn's architecture is protein_mpnn; keying on it served the wrong weights."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / blob).write_text("b")
    (weights / "periodic_table.bin").write_text("t")
    entry = entrypoint_tree(tmp_path)
    native = Native(weights, ["GGG"])
    sequences, record = redesign(
        backbone(tmp_path / "b.pdb"),
        tmp_path / "out",
        python="python",
        entrypoint=entry,
        model_type=model_type,
        seed=1,
        samples=1,
        native_worker=native,
        environment={},
    )
    assert sequences == ["GGG"]
    assert record["worker_policy"] == "cf-mpnn native CUDA, resident"
    assert native.calls[0]["checkpoint"] == CHECKPOINTS[model_type][1]
    assert blob in record["argv"][-1]


def test_a_missing_blob_falls_through_instead_of_substituting(tmp_path):
    """No blob for this checkpoint means the Python entrypoint, never another model."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "proteinmpnn_v_48_020.bin").write_text("b")
    native = Native(weights, ["GGG"])
    assert native.supports("protein_mpnn", "abmpnn.pt") is False
    assert native.supports("protein_mpnn", "proteinmpnn_v_48_020.pt") is True


def test_native_redesign_requires_no_unused_python_source_or_checkpoint(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "solublempnn_v_48_020.bin").write_text("b")
    native = Native(weights, ["GGG"])
    sequences, record = redesign(
        backbone(tmp_path / "b.pdb"),
        tmp_path / "out",
        python="not-installed",
        entrypoint=None,
        model_type="soluble_mpnn",
        seed=1,
        samples=1,
        native_worker=native,
        environment={},
    )
    assert sequences == ["GGG"]
    assert record["entrypoint_sha256"] is None
    assert record["checkpoint_sha256"] is None
    assert record["native_request"]["blob_sha256"]


def test_scored_native_redesign_keeps_only_the_top_draws(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "solublempnn_v_48_020.bin").write_text("b")
    native = Native(weights, [("AAA", 0.2), ("GGG", 0.8), ("KKK", 0.8)])
    native.supports_scored_sampling = True
    sequences, record = redesign(
        backbone(tmp_path / "b.pdb"),
        tmp_path / "out",
        python="not-installed",
        entrypoint=None,
        model_type="soluble_mpnn",
        seed=1,
        samples=2,
        candidate_draws=3,
        native_worker=native,
        environment={},
    )
    assert native.calls[0]["scored"] and native.calls[0]["samples"] == 3
    assert sequences == ["GGG", "KKK"]
    assert record["selected_draw_indices"] == [1, 2]


def test_ranked_redesign_uses_public_fasta_scores_with_an_older_worker(
    tmp_path, monkeypatch
):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "solublempnn_v_48_020.bin").write_text("b")
    native = Native(weights, [])
    native.supports_scored_sampling = False

    def public_mpnn(argv, **kwargs):
        assert argv[argv.index("--batch_size") + 1] == "3"
        seqs = Path(argv[argv.index("--out_folder") + 1]) / "seqs"
        seqs.mkdir()
        (seqs / "input.fa").write_text(
            ">original\nGGG\n>id=1, overall_confidence=0.2\nAGA\n"
            ">id=2, overall_confidence=0.7\nSGS\n"
            ">id=3, overall_confidence=0.9\nKGA\n"
        )

    monkeypatch.setattr("proteinhunters.redesign.subprocess.run", public_mpnn)
    sequences, record = redesign(
        backbone(tmp_path / "b.pdb"),
        tmp_path / "out",
        python="python",
        entrypoint=entrypoint_tree(tmp_path),
        model_type="soluble_mpnn",
        seed=1,
        samples=2,
        candidate_draws=3,
        fixed={1: "G"},
        native_worker=native,
        environment={},
    )
    assert not native.calls
    assert sequences == ["KGA", "SGS"]
    assert record["selected_draw_indices"] == [2, 1]


def test_an_empty_native_checkpoint_is_not_supported(tmp_path):
    (tmp_path / "abmpnn.bin").touch()
    assert not Native(tmp_path, []).supports("protein_mpnn", "abmpnn.pt")


def test_ligand_mpnn_declines_without_the_periodic_table(tmp_path):
    """Its node features read the table; without it the atom context is silently wrong."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "ligandmpnn_v_32_010_25.bin").write_text("b")
    native = Native(weights, ["GGG"])
    assert native.supports("ligand_mpnn", "ligandmpnn_v_32_010_25.pt") is False
    (weights / "periodic_table.bin").write_text("t")
    assert native.supports("ligand_mpnn", "ligandmpnn_v_32_010_25.pt") is True


def test_bias_and_fixed_reach_the_binary(tmp_path):
    """Both were refused before; the pipeline sets them on most real runs."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "solublempnn_v_48_020.bin").write_text("b")
    entry = entrypoint_tree(tmp_path)
    native = Native(weights, ["GAA"])
    redesign(
        backbone(tmp_path / "b.pdb"),
        tmp_path / "out",
        python="python",
        entrypoint=entry,
        model_type="soluble_mpnn",
        seed=1,
        samples=1,
        bias="A:1.5",
        fixed={0: "G"},
        native_worker=native,
        environment={},
    )
    assert native.calls[0]["bias"] == "A:1.5"
    assert native.calls[0]["fixed"] == [0]


def test_a_moved_fixed_residue_is_an_error(tmp_path):
    """A mis-indexed --fixed would otherwise be silent; the identity is re-checked."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "solublempnn_v_48_020.bin").write_text("b")
    entry = entrypoint_tree(tmp_path)
    native = Native(weights, ["AAA"])
    with pytest.raises(ValueError, match="fixed residue"):
        redesign(
            backbone(tmp_path / "b.pdb"),
            tmp_path / "out",
            python="python",
            entrypoint=entry,
            model_type="soluble_mpnn",
            seed=1,
            samples=1,
            fixed={0: "G"},
            native_worker=native,
            environment={},
        )


def test_every_model_type_the_cascade_can_pick_is_served_natively():
    """A complete checkpoint inventory supports every public model family."""
    from proteinhunters.workflows.generate import DEFAULT_CF_MPNN, mpnn_model_type

    weights = Path(DEFAULT_CF_MPNN).parent / "mpnn/weights"
    if not weights.is_dir():
        pytest.skip("cf-mpnn weights are not built in this checkout")
    session = MpnnNativeSession(DEFAULT_CF_MPNN, weights)
    required = {session.blob_name(checkpoint) for _, checkpoint in CHECKPOINTS.values()}
    required |= {session.blob_name(session.NA_CHECKPOINT), "periodic_table.bin"}
    if not all((weights / name).is_file() for name in required):
        pytest.skip("The complete native checkpoint inventory is not configured")
    reachable = {
        mpnn_model_type([], "dna"),
        mpnn_model_type([{"ligand": {}}], "protein"),
        mpnn_model_type([], "antibody"),
        mpnn_model_type([], "protein"),
    }
    reachable |= {
        mpnn_model_type([], "protein", requested=r)
        for r in ("soluble_mpnn", "protein_mpnn", "ligand_mpnn", "abmpnn")
    }
    for model_type in sorted(reachable):
        if model_type == "na_mpnn":
            assert session.supports("na_mpnn"), model_type
            continue
        architecture, checkpoint = CHECKPOINTS[model_type]
        assert session.supports(architecture, checkpoint), model_type
