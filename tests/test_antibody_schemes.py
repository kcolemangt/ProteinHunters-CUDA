"""CDR boundaries must be read in the numbering they belong to.

The mocked tests in test_antibody_cdr.py only ever exercise IMGT, so they cannot
see a scheme applied to the wrong table. These run the real ANARCI where it is
installed and check that each scheme selects a loop rather than framework.
"""

import pytest

from proteinhunters.antibody import (
    IMGT_CDRS,
    SCHEME_CDRS,
    SCHEMES,
    anarci_available,
    cdr_bounds,
    detect_cdr_positions,
)

# The VHH shipped in examples/run_proteinhunters.py.
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
# Framework 4 of that VHH. A scheme read against the wrong table lands here.
FRAMEWORK_4 = "WGQGTQVTVSS"

def _anarci_usable():
    """Importable is not enough: ANARCI shells out to HMMER's `hmmscan`."""
    if not anarci_available():
        return False, "ANARCI is not installed"
    detected, why = detect_cdr_positions(VHH, scheme="imgt")
    if not detected:
        return False, f"ANARCI is installed but not usable: {why}"
    return True, ""


_USABLE, _WHY = _anarci_usable()
needs_anarci = pytest.mark.skipif(not _USABLE, reason=_WHY)


def test_every_offered_scheme_has_a_table_for_both_chain_types():
    for scheme in SCHEMES:
        for chain_type in ("H", "K", "L"):
            bounds = cdr_bounds(scheme, chain_type)
            assert bounds is not None, f"{scheme}/{chain_type}"
            assert [name for name, _s, _e in bounds] == ["CDR1", "CDR2", "CDR3"]


def test_imgt_is_chain_independent_and_the_others_are_not():
    """IMGT numbers heavy and light alike; Kabat and Chothia do not."""
    assert SCHEME_CDRS["imgt"]["H"] == SCHEME_CDRS["imgt"]["L"] == IMGT_CDRS
    for scheme in ("kabat", "chothia", "martin"):
        assert SCHEME_CDRS[scheme]["H"] != SCHEME_CDRS[scheme]["L"]


def test_an_unknown_scheme_is_refused_before_anarci_runs():
    detected, why = detect_cdr_positions(VHH, scheme="aho")
    assert detected is None
    assert "aho" in why and "imgt" in why


def _selected(detected):
    out = []
    for span in detected.split(","):
        start, end = (int(part) for part in span.split("-"))
        out.append(VHH[start - 1 : end])
    return out


@needs_anarci
@pytest.mark.parametrize("scheme", SCHEMES)
def test_no_scheme_selects_framework(scheme):
    """The bug this guards: IMGT 105-117 is CDR3 in IMGT and FR4 in Kabat."""
    detected, info = detect_cdr_positions(VHH, scheme=scheme)
    assert detected, info
    for loop in _selected(detected):
        assert loop not in FRAMEWORK_4, f"{scheme} selected framework: {loop}"


@needs_anarci
@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_scheme_finds_the_cdr3_inside_the_junction(scheme):
    """CDR3 lies between the conserved cysteine and the FR4 tryptophan."""
    cys = VHH.index("YYC") + 3
    trp = VHH.index(FRAMEWORK_4)
    _, _, cdr3 = (
        tuple(int(part) for part in span.split("-"))
        for span in detect_cdr_positions(VHH, scheme=scheme)[0].split(",")
    )
    assert cys < cdr3[0] <= cdr3[1] <= trp


# Trastuzumab, whose CDRs are published, so this is ground truth from outside
# this project rather than a value recorded from its own output.
TRAST_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRAST_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDF"
    "TLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
LINKER = "GGGGSGGGGSGGGGS"
TRAST_SCFV = TRAST_VH + LINKER + TRAST_VL

TRAST_KABAT = [
    "DTYIH",
    "RIYPTNGYTRYADSVKG",
    "WGGDGFYAMDY",
    "RASQDVNTAVA",
    "SASFLYS",
    "QQHYTTPPT",
]


@needs_anarci
def test_kabat_cdrs_of_trastuzumab_match_the_published_ones():
    """The light-chain rows of the table, against a reference outside this repo."""
    detected, info = detect_cdr_positions(TRAST_SCFV, scheme="kabat")
    assert detected, info
    spans = [
        TRAST_SCFV[int(a) - 1 : int(b)]
        for a, b in (span.split("-") for span in detected.split(","))
    ]
    assert spans == TRAST_KABAT


@needs_anarci
@pytest.mark.parametrize("scheme", SCHEMES)
def test_an_scfv_puts_no_loop_in_the_linker(scheme):
    """The light domain is offset past the linker, so its CDRs must clear it."""
    detected, info = detect_cdr_positions(TRAST_SCFV, scheme=scheme)
    assert detected, info
    assert info["kind"] == "scfv" and info["domains"] == 2
    for span in detected.split(","):
        start, end = (int(part) for part in span.split("-"))
        assert LINKER[:5] not in TRAST_SCFV[start - 1 : end]


@needs_anarci
def test_the_shipped_example_positions_are_what_anarci_detects():
    """examples/run_proteinhunters.py hard-codes these so it runs without ANARCI."""
    import importlib.util
    from pathlib import Path

    runner = Path(__file__).resolve().parent.parent / "examples" / "run_proteinhunters.py"
    spec = importlib.util.spec_from_file_location("run_proteinhunters", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    detected, _ = detect_cdr_positions(module.VHH, scheme="imgt")
    assert module.CDR_POSITIONS == detected
