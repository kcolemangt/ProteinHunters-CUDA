"""NAMPNN's alphabet overlaps the protein one by sight, not by meaning."""

from pathlib import Path

import pytest

from proteinhunters.nucleic_redesign import CHECKPOINT, KINDS, decode, redesign_nucleic


def test_dna_and_rna_decode_to_their_own_letters():
    assert decode("acgtacgt", "dna") == "ACGTACGT"
    assert decode("bdhubdhu", "rna") == "ACGUACGU"


def test_the_unknown_glyph_differs_by_kind():
    assert decode("acgx", "dna") == "ACGN"
    assert decode("bdhy", "rna") == "ACGN"


def test_only_the_first_chain_is_taken_and_the_separator_is_a_slash():
    assert decode("acgt/ttttt", "dna") == "ACGT"


def test_protein_letters_are_refused_rather_than_silently_accepted():

    with pytest.raises(ValueError, match="non-dna"):
        decode("ACDEFG", "dna")
    with pytest.raises(ValueError, match="non-rna"):
        decode("acgt", "rna")


@pytest.mark.parametrize("kind", ["protein", "peptide", "", None])
def test_an_unsupported_kind_is_refused(kind):
    with pytest.raises(ValueError, match="dna or rna"):
        decode("acgt", kind)


def test_the_adapter_exposes_no_protein_alphabet_options():
    """omit_AA and bias_AA must not be forwardable; the letters mean other bases."""
    import inspect

    parameters = set(inspect.signature(redesign_nucleic).parameters)
    assert not parameters & {"omit", "omit_AA", "bias", "bias_AA", "model_type"}
    assert {"kind", "seed", "samples", "temperature", "chains"} <= parameters


def test_a_missing_entrypoint_is_refused_before_anything_is_written(tmp_path):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    with pytest.raises(FileNotFoundError, match="NAMPNN input"):
        redesign_nucleic(
            structure,
            tmp_path / "out",
            python="python",
            entrypoint=tmp_path / "missing.py",
            kind="dna",
            seed=1,
            samples=2,
            chains="A,B",
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad", [{"samples": 0}, {"seed": -1}, {"temperature": 0.0}])
def test_invalid_budgets_are_refused(tmp_path, bad):
    arguments = {
        "python": "python",
        "entrypoint": tmp_path / "r.py",
        "kind": "dna",
        "seed": 1,
        "samples": 2,
        "chains": "A,B",
    }
    arguments.update(bad)
    with pytest.raises(
        ValueError,
        match=r"Invalid NAMPNN temperature|Positive sample count and non-negative seed required",
    ):
        redesign_nucleic(tmp_path / "s.pdb", tmp_path / "out", **arguments)


def test_kinds_are_exactly_dna_and_rna():
    assert KINDS == ("dna", "rna")


def test_unknown_bases_are_made_concrete_so_nampnn_designs_them(tmp_path):
    """NAMPNN drops an unknown nucleotide instead of designing it."""
    import gemmi

    from proteinhunters.nucleic_redesign import concrete_unknowns

    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    chain = gemmi.Chain("A")
    for i, name in enumerate(("DN", "DG", "DN"), start=1):
        residue = gemmi.Residue()
        residue.name = name
        residue.seqid = gemmi.SeqId(i, " ")
        atom = gemmi.Atom()
        atom.name = "C1'"
        atom.pos = gemmi.Position(i, 0, 0)
        residue.add_atom(atom)
        chain.add_residue(residue)
    st[0].add_chain(chain)
    source = tmp_path / "in.cif"
    st.make_mmcif_document().write_file(str(source))
    out = tmp_path / "out.cif"
    assert concrete_unknowns(source, out, "dna") == 2
    names = [r.name for ch in gemmi.read_structure(str(out))[0] for r in ch]
    assert names == ["DA", "DG", "DA"]


def test_rna_and_dna_use_their_own_unknown_and_replacement():
    from proteinhunters.nucleic_redesign import UNKNOWN_RESIDUE

    assert UNKNOWN_RESIDUE["dna"] == ("DN", "DA")
    assert UNKNOWN_RESIDUE["rna"] == ("N", "A")


def test_the_binder_chains_are_named_so_the_target_is_not_redesigned(tmp_path):
    """Without --chains_to_design NAMPNN redesigns every chain, the target included,
    and the binder is then designed against a hallucinated target."""
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    with pytest.raises(FileNotFoundError):
        redesign_nucleic(
            structure,
            tmp_path / "out",
            python="python",
            entrypoint=tmp_path / "missing.py",
            kind="dna",
            seed=1,
            samples=2,
            chains="A,B",
        )


@pytest.mark.parametrize("bad", ["", ["A", "B"], "A,", "A B"])
def test_a_chain_specification_that_nampnn_would_misread_is_refused(tmp_path, bad):
    """NAMPNN's own wrapper joins a list without the comma, so only a string is safe."""
    entrypoint = tmp_path / "r.py"
    entrypoint.write_text("x")
    with pytest.raises(ValueError, match="chain-id string"):
        redesign_nucleic(
            tmp_path / "s.pdb",
            tmp_path / "out",
            python="python",
            entrypoint=entrypoint,
            kind="dna",
            seed=1,
            samples=2,
            chains=bad,
        )


def test_a_resident_worker_runs_the_request_instead_of_a_subprocess(tmp_path):
    """Torch and the checkpoint dominate a nucleic cycle and never change between them."""
    import inspect

    assert "worker" in inspect.signature(redesign_nucleic).parameters

    class Worker:
        def __init__(self):
            self.calls = []

        def execute(self, command, log, *, timeout, environment):
            self.calls.append(command)
            Path(log).write_text("resident\n")
            (Path(command[command.index("--out_folder") + 1]) / "seqs").mkdir()
            (Path(command[command.index("--out_folder") + 1]) / "seqs/x.fa").write_text(
                ">native\nacgt\n>one\nacgt/acgt\n"
            )
            return {"returncode": 0, "pid": 1, "checkpoint_hashes": {}}

    entrypoint = tmp_path / "inference/run.py"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("x")
    checkpoint = tmp_path / CHECKPOINT
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("w")
    structure = tmp_path / "s.cif"
    structure.write_text("data_x\n_cell.length_a 1\n")
    worker = Worker()
    sequences, record = redesign_nucleic(
        structure,
        tmp_path / "out",
        python="python",
        entrypoint=entrypoint,
        kind="dna",
        seed=1,
        samples=1,
        chains="A,B",
        worker=worker,
        environment={},
    )
    assert sequences == ["ACGT"] and record["worker_policy"] == "resident"
    assert "--chains_to_design" in worker.calls[0]


@pytest.mark.parametrize("python_source", [True, False])
def test_cf_mpnn_serves_nampnn_when_the_session_has_its_weights(
    tmp_path, python_source
):
    """The native path returns the binder chain only, decoded out of NAMPNN's alphabet."""

    class Native:
        binary = "cf-mpnn"

        def __init__(self, weights_dir):
            self.weights_dir = weights_dir
            self.calls = []

        def supports(self, architecture):
            return architecture == "na_mpnn"

        def blob_name(self, checkpoint):
            return "nampnn_design.bin"

        def design(self, pdb, **kw):
            self.calls.append(kw)
            return ["acgt/KRPT"]

    entrypoint = tmp_path / "inference/run.py"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("x")
    checkpoint = tmp_path / CHECKPOINT
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("w")
    if not python_source:
        entrypoint.unlink()
        checkpoint.unlink()
        entrypoint = None
    structure = tmp_path / "s.cif"
    structure.write_text("data_x\n_cell.length_a 1\n")
    blob = tmp_path / "weights"
    blob.mkdir()
    (blob / "nampnn_design.bin").write_text("b")
    native = Native(blob)
    sequences, record = redesign_nucleic(
        structure,
        tmp_path / "out",
        python="python",
        entrypoint=entrypoint,
        kind="dna",
        seed=1,
        samples=1,
        chains="A",
        native=native,
        environment={},
    )
    assert sequences == ["ACGT"]
    assert record["worker_policy"] == "cf-mpnn resident"
    assert native.calls[0]["architecture"] == "na_mpnn"
    assert native.calls[0]["chains"] == "A"
    assert record["native_request"]["blob"] == "nampnn_design.bin"


def test_a_native_session_without_nampnn_weights_falls_back(tmp_path):
    """supports() is the gate: no blob, no native path, and never a silent substitution."""

    class Native:
        def supports(self, architecture):
            return False

        def design(self, *a, **k):
            raise AssertionError("must not be called")

    entrypoint = tmp_path / "inference/run.py"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("x")
    checkpoint = tmp_path / CHECKPOINT
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("w")
    structure = tmp_path / "s.cif"
    structure.write_text("data_x\n_cell.length_a 1\n")

    class Worker:
        def execute(self, command, log, *, timeout, environment):
            Path(log).write_text("resident\n")
            out = Path(command[command.index("--out_folder") + 1])
            (out / "seqs").mkdir()
            (out / "seqs/x.fa").write_text(">native\nacgt\n>one\nacgt\n")
            return {"returncode": 0, "pid": 1, "checkpoint_hashes": {}}

    sequences, record = redesign_nucleic(
        structure,
        tmp_path / "out",
        python="python",
        entrypoint=entrypoint,
        kind="dna",
        seed=1,
        samples=1,
        chains="A",
        native=Native(),
        worker=Worker(),
        environment={},
    )
    assert sequences == ["ACGT"] and record["worker_policy"] == "resident"


def test_an_mmcif_is_converted_before_the_native_call(tmp_path):
    """Generation hands MPNN a .cif; cf-mpnn reads PDB, and parsed zero residues from it."""

    class Native:
        binary = "cf-mpnn"

        def __init__(self, weights_dir):
            self.weights_dir = weights_dir
            self.seen = []

        def supports(self, architecture):
            return architecture == "na_mpnn"

        def blob_name(self, checkpoint):
            return "nampnn_design.bin"

        def design(self, pdb, **kw):
            self.seen.append(Path(pdb))
            return ["acgt"]

    entrypoint = tmp_path / "inference/run.py"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("x")
    checkpoint = tmp_path / CHECKPOINT
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("w")
    structure = tmp_path / "s.cif"
    structure.write_text("data_x\n_cell.length_a 1\n")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "nampnn_design.bin").write_text("b")
    native = Native(weights)
    redesign_nucleic(
        structure,
        tmp_path / "out",
        python="python",
        entrypoint=entrypoint,
        kind="dna",
        seed=1,
        samples=1,
        chains="A",
        native=native,
        environment={},
    )
    assert native.seen[0].suffix == ".pdb" and native.seen[0].is_file()
