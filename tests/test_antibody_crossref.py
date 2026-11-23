"""Our CDR boundaries against the antibody-design tools that publish theirs.

ANARCI numbers a sequence but exports no CDR boundary table, so every tool
carries its own. That makes the table the place to get it wrong quietly, and
the only real check is agreement with implementations written independently.

The tables below are transcribed from those projects, with provenance, so a
drift in ours fails here against a named counterpart rather than in a design run.
"""

import pytest

from proteinhunters.antibody import (
    SCHEMES,
    anarci_available,
    cdr_bounds,
    detect_cdr_positions,
    numbering_for,
)

# AbNumber, abnumber/common.py SCHEME_BORDERS. Published there as start
# coordinates (CDR1, FR2, CDR2, FR3, CDR3, FR4, end); converted to the inclusive
# (first, last) pairs this project uses. AbNumber is what the Germinal preprint
# cites for numbering.
ABNUMBER = {
    ("imgt", "H"): ((27, 38), (56, 65), (105, 117)),
    ("imgt", "L"): ((27, 38), (56, 65), (105, 117)),
    ("kabat", "H"): ((31, 35), (50, 65), (95, 102)),
    ("kabat", "L"): ((24, 34), (50, 56), (89, 97)),
    ("chothia", "H"): ((26, 32), (52, 56), (95, 102)),
    ("chothia", "L"): ((24, 34), (50, 56), (89, 97)),
    ("north", "H"): ((23, 35), (50, 58), (93, 102)),
    ("north", "L"): ((24, 34), (49, 56), (89, 97)),
}

# RFantibody, scripts/util/chothia2HLT.py get_cdr_ranges(). Chothia only.
RFANTIBODY_CHOTHIA = {
    ("chothia", "H"): ((26, 32), (52, 56), (95, 102)),
    ("chothia", "L"): ((24, 34), (50, 56), (89, 97)),
}


def _ours(scheme, chain):
    return tuple((start, end) for _name, start, end in cdr_bounds(scheme, chain))


@pytest.mark.parametrize("key", sorted(ABNUMBER))
def test_boundaries_agree_with_abnumber(key):
    assert _ours(*key) == ABNUMBER[key]


@pytest.mark.parametrize("key", sorted(RFANTIBODY_CHOTHIA))
def test_chothia_boundaries_agree_with_rfantibody(key):
    assert _ours(*key) == RFANTIBODY_CHOTHIA[key]


def test_north_is_read_in_chothia_numbering_and_the_rest_in_their_own():
    """A definition is written in some numbering, not always its own name.

    AbNumber renumbers to `cdr_definition` before cutting, mapping north onto
    chothia (abnumber/chain.py: `scheme=... if ... != 'north' else 'chothia'`).
    """
    assert numbering_for("north") == "chothia"
    for definition in SCHEMES:
        if definition != "north":
            assert numbering_for(definition) == definition


def test_north_heavy_loops_are_wider_than_chothia():
    """North is drawn from structural contacts, so it takes in more residues."""
    for name in range(3):
        north, chothia = _ours("north", "H")[name], _ours("chothia", "H")[name]
        assert north[0] <= chothia[0] and north[1] >= chothia[1]
    assert _ours("north", "H") != _ours("chothia", "H")


def test_martin_reuses_the_chothia_loops():
    """Martin is Chothia numbering with corrected insertion placement.

    Neither AbNumber nor RFantibody offers a Martin CDR definition, so this row
    has no external counterpart; it is pinned to Chothia deliberately.
    """
    for chain in ("H", "L"):
        assert _ours("martin", chain) == _ours("chothia", chain)


# Germinal, pdbs/nb.pdb - the nanobody scaffold its configs/run/vhh.yaml is
# written against. That config declares cdr_lengths [11, 8, 18] and fw_lengths
# [25, 17, 38, 14], which its compute_cdr_positions() turns into these spans.
# Germinal never numbers at runtime: the framework is fixed, so the layout is
# arithmetic over declared lengths. That makes it an independent statement of
# where the loops are, arrived at without ANARCI in the loop.
GERMINAL_NB = (
    "QVQLVESGGGLVQPGGSLRLSCAASGGSEYSYSTFSLGWFRQAPGQGLEAVAAIASMGGLTYYADSVKGRFT"
    "ISRDNSKNTLYLQMNSLRAEDTAVYYCAAVRGYFMRLPSSHNFRYWGQGTLVTVSSRGR"
)
GERMINAL_NB_CDRS = "26-36,54-61,100-117"


def _anarci_usable():
    if not anarci_available():
        return False
    return bool(detect_cdr_positions(GERMINAL_NB, scheme="imgt")[0])


needs_anarci = pytest.mark.skipif(
    not _anarci_usable(),
    reason="ANARCI is unavailable or cannot run (HMMER's hmmscan missing)",
)


@needs_anarci
def test_imgt_detection_reproduces_germinals_declared_nanobody_layout():
    detected, info = detect_cdr_positions(GERMINAL_NB, scheme="imgt")
    assert info["kind"] == "vhh"
    assert detected == GERMINAL_NB_CDRS
    # and the declared lengths account for the whole chain
    assert len(GERMINAL_NB) == 25 + 11 + 17 + 8 + 38 + 18 + 14


# The same comparison on Germinal's scFv scaffold (pdbs/scfv.pdb, trastuzumab)
# agrees on five of six loops. Its configs/run/scfv.yaml declares an L2 of six
# residues, 185-190 SASFLY. Under IMGT only 56, 57 and 65 are occupied there -
# the standard kappa gapping - so IMGT CDR2 is the three residues SAS, and
# 188-190 are IMGT 66-68, framework 3. Germinal's README calls its scFv configs
# preliminary, and its lengths say how many residues to design rather than
# claiming an IMGT boundary, so this records the divergence rather than judging
# it. It is pinned because a silent change on either side should be visible.
GERMINAL_SCFV = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISA"
    "DTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQSPS"
    "SLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPE"
    "DFATYYCQQHYTTPPTFGQGTKVEIK"
)
GERMINAL_SCFV_DECLARED = ["26-33", "51-58", "97-109", "162-167", "185-190", "224-232"]
LIGHT_CDR2 = 4


@needs_anarci
def test_scfv_agrees_with_germinal_except_the_light_chain_cdr2():
    detected, _info = detect_cdr_positions(GERMINAL_SCFV, scheme="imgt")
    ours = detected.split(",")
    assert len(ours) == len(GERMINAL_SCFV_DECLARED)
    for index, (mine, theirs) in enumerate(zip(ours, GERMINAL_SCFV_DECLARED)):
        if index == LIGHT_CDR2:
            assert mine == "185-187", "IMGT kappa CDR2 is three residues"
            assert theirs == "185-190"
        else:
            assert mine == theirs


# ---------------------------------------------------------------------------
# Live agreement, when AbNumber itself is installed. The tables above are the
# portable check; this one runs their code against ours on real sequences, so a
# difference in how the boundaries are APPLIED - insertion handling, chain-type
# dispatch, the renumbering north needs - fails here too.

try:
    from abnumber import Chain as _AbChain
except Exception:  # pragma: no cover - AbNumber is an optional dev dependency
    _AbChain = None

needs_abnumber = pytest.mark.skipif(
    _AbChain is None or not _anarci_usable(),
    reason="AbNumber (or a usable ANARCI) is not installed",
)

TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDF"
    "TLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
LIVE_SEQUENCES = {
    "germinal_nb": GERMINAL_NB,
    "trastuzumab_vh": TRASTUZUMAB_VH,
    "trastuzumab_vl": TRASTUZUMAB_VL,
}
# martin has no AbNumber counterpart; see test_martin_reuses_the_chothia_loops.
LIVE_DEFINITIONS = [d for d in SCHEMES if d != "martin"]


@needs_abnumber
@pytest.mark.parametrize("name", sorted(LIVE_SEQUENCES))
@pytest.mark.parametrize("definition", LIVE_DEFINITIONS)
def test_detection_matches_abnumber_on_real_sequences(name, definition):
    sequence = LIVE_SEQUENCES[name]
    chain = _AbChain(
        sequence, scheme=numbering_for(definition), cdr_definition=definition
    )
    theirs = [chain.cdr1_seq, chain.cdr2_seq, chain.cdr3_seq]

    detected, _info = detect_cdr_positions(sequence, scheme=definition)
    ours = [
        sequence[int(start) - 1 : int(end)]
        for start, end in (span.split("-") for span in detected.split(","))
    ]
    assert ours == theirs
