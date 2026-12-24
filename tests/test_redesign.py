"""Interface fixing: BoltzDesign's rule, held at the fold's identities."""

import gemmi
import pytest

from proteinhunters.redesign import interface_residues


def write_complex(path, binder, target, offset):
    """Two chains of CA-only glycines; `offset` angstroms apart along x."""
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    for name, count, shift in (("A", binder, 0.0), ("B", target, offset)):
        chain = gemmi.Chain(name)
        for i in range(count):
            residue = gemmi.Residue()
            residue.name, residue.seqid = "GLY", gemmi.SeqId(i + 1, " ")
            atom = gemmi.Atom()
            atom.name, atom.element = "CA", gemmi.Element("C")
            atom.pos = gemmi.Position(shift, float(i) * 4.0, 0.0)
            residue.add_atom(atom)
            chain.add_residue(residue)
        st[0].add_chain(chain)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def test_contacts_are_found_and_bounded_by_the_cutoff(tmp_path):
    job = write_complex(tmp_path / "c.cif", binder=6, target=6, offset=3.0)
    close = interface_residues(job, cutoff=4.0)
    assert close, "chains 3 A apart must contact"
    assert set(close) <= set(range(6))
    assert all(code == "G" for code in close.values())

    assert interface_residues(job, cutoff=2.0) == {}


def test_a_wider_cutoff_is_a_superset(tmp_path):
    job = write_complex(tmp_path / "c.cif", binder=8, target=8, offset=5.0)
    assert set(interface_residues(job, cutoff=4.0)) <= set(
        interface_residues(job, cutoff=8.0)
    )


def test_a_distant_target_fixes_nothing(tmp_path):
    job = write_complex(tmp_path / "far.cif", binder=5, target=5, offset=40.0)
    assert interface_residues(job, cutoff=4.0) == {}


def test_a_monomer_fixes_nothing(tmp_path):
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    chain = gemmi.Chain("A")
    for i in range(4):
        residue = gemmi.Residue()
        residue.name, residue.seqid = "ALA", gemmi.SeqId(i + 1, " ")
        atom = gemmi.Atom()
        atom.name, atom.element = "CA", gemmi.Element("C")
        atom.pos = gemmi.Position(0.0, float(i) * 4.0, 0.0)
        residue.add_atom(atom)
        chain.add_residue(residue)
    st[0].add_chain(chain)
    st.setup_entities()
    path = tmp_path / "mono.cif"
    st.make_mmcif_document().write_file(str(path))
    assert interface_residues(path) == {}


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf")])
def test_an_unusable_cutoff_is_refused(tmp_path, cutoff):
    job = write_complex(tmp_path / "c.cif", binder=3, target=3, offset=3.0)
    with pytest.raises(ValueError, match=r"Invalid interface cutoff"):
        interface_residues(job, cutoff=cutoff)


def test_identities_match_the_structure_so_redesign_accepts_them(tmp_path):
    """`redesign` re-reads the identities and refuses a mismatch; ours come from the file."""
    job = write_complex(tmp_path / "c.cif", binder=6, target=6, offset=3.0)
    fixed = interface_residues(job, cutoff=4.0)
    binder = [
        r
        for r in gemmi.read_structure(str(job))[0]["A"]
        if any(a.name == "CA" for a in r)
    ]
    for index, code in fixed.items():
        assert (
            gemmi.find_tabulated_residue(binder[index].name).one_letter_code.upper()
            == code
        )


def test_unk_to_gly_is_column_aware_not_a_blanket_replace():
    """The reference's blanket replace also rewrites segment ids and atom names."""
    from proteinhunters.redesign import _unk_to_gly

    line = (
        "ATOM      1  N   UNK A   1      11.104  13.207  10.000  1.00  0.00      UNK  N"
    )
    out = _unk_to_gly(line)
    assert out[17:20] == "GLY"
    assert out[72:76] == "UNK "
    assert line.replace("UNK", "GLY")[72:76] == "GLY "


def test_unk_to_gly_matches_the_blanket_replace_when_unk_is_only_a_residue_name():
    """Byte-identical to the reference in the normal case, so results do not move."""
    from proteinhunters.redesign import _unk_to_gly

    text = "\n".join(
        [
            "ATOM      1  N   UNK A   1      11.104  13.207  10.000  1.00  0.00           N",
            "ATOM      2  CA  UNK A   1      12.560  13.207  10.000  1.00  0.00           C",
            "ATOM      3  N   ALA A   2      13.000  14.000  10.000  1.00  0.00           N",
            "TER",
            "END",
        ]
    )
    assert _unk_to_gly(text) == text.replace("UNK", "GLY")


def test_unk_to_gly_leaves_non_coordinate_records_alone():
    from proteinhunters.redesign import _unk_to_gly

    for line in ("REMARK   UNK placeholder", "SEQRES   1 A    1  UNK", "HEADER UNK"):
        assert _unk_to_gly(line) == line


def test_unk_to_gly_rewrites_hetatm_residue_names_too():
    from proteinhunters.redesign import _unk_to_gly

    line = (
        "HETATM    1  C1  UNK B   1       0.000   0.000   0.000  1.00  0.00           C"
    )
    assert _unk_to_gly(line)[17:20] == "GLY"
