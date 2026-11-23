"""CDR boundaries must be read in the numbering they belong to.

The mocked tests in test_antibody_cdr.py only ever exercise IMGT, so they cannot
see a definition applied to the wrong table. These run the real ANARCI where it
is installed and check that each definition selects a loop, not framework.

`detect_cdr_positions(scheme=...)` keeps its parameter name, but what it takes
is a CDR definition; see tests/test_antibody_crossref.py for why the two are not
the same thing.
"""

import pytest
from antibodies import (
    FRAMEWORK_4,
    LINKER,
    TRASTUZUMAB_KABAT,
    TRASTUZUMAB_SCFV,
    VHH,
    needs_anarci,
)

from proteinhunters.antibody import (
    IMGT_CDRS,
    SCHEME_CDRS,
    SCHEMES,
    cdr_bounds,
    detect_cdr_positions,
)


def test_every_offered_definition_has_a_table_for_both_chain_types():
    for scheme in SCHEMES:
        for chain_type in ("H", "K", "L"):
            bounds = cdr_bounds(scheme, chain_type)
            assert bounds is not None, f"{scheme}/{chain_type}"
            assert [name for name, _s, _e in bounds] == ["CDR1", "CDR2", "CDR3"]


def test_imgt_is_chain_independent_and_the_others_are_not():
    """IMGT draws heavy and light alike; Kabat, Chothia and North do not."""
    assert SCHEME_CDRS["imgt"]["H"] == SCHEME_CDRS["imgt"]["L"] == IMGT_CDRS
    for scheme in ("kabat", "chothia", "martin", "north"):
        assert SCHEME_CDRS[scheme]["H"] != SCHEME_CDRS[scheme]["L"]


def test_an_unknown_definition_is_refused_before_anarci_runs():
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
def test_no_definition_selects_framework(scheme):
    """The bug this guards: IMGT 105-117 is CDR3 in IMGT and FR4 in Kabat."""
    detected, info = detect_cdr_positions(VHH, scheme=scheme)
    assert detected, info
    for loop in _selected(detected):
        assert loop not in FRAMEWORK_4, f"{scheme} selected framework: {loop}"


@needs_anarci
@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_definition_finds_the_cdr3_inside_the_junction(scheme):
    """CDR3 lies between the conserved cysteine and the FR4 tryptophan."""
    cys = VHH.index("YYC") + 3
    trp = VHH.index(FRAMEWORK_4)
    _, _, cdr3 = (
        tuple(int(part) for part in span.split("-"))
        for span in detect_cdr_positions(VHH, scheme=scheme)[0].split(",")
    )
    assert cys < cdr3[0] <= cdr3[1] <= trp


@needs_anarci
def test_kabat_cdrs_of_trastuzumab_match_the_published_ones():
    """The light-chain rows of the table, against a reference outside this repo."""
    detected, info = detect_cdr_positions(TRASTUZUMAB_SCFV, scheme="kabat")
    assert detected, info
    spans = [
        TRASTUZUMAB_SCFV[int(a) - 1 : int(b)]
        for a, b in (span.split("-") for span in detected.split(","))
    ]
    assert spans == TRASTUZUMAB_KABAT


@needs_anarci
@pytest.mark.parametrize("scheme", SCHEMES)
def test_an_scfv_puts_no_loop_in_the_linker(scheme):
    """The light domain is offset past the linker, so its CDRs must clear it."""
    detected, info = detect_cdr_positions(TRASTUZUMAB_SCFV, scheme=scheme)
    assert detected, info
    assert info["kind"] == "scfv" and info["domains"] == 2
    for span in detected.split(","):
        start, end = (int(part) for part in span.split("-"))
        assert LINKER[:5] not in TRASTUZUMAB_SCFV[start - 1 : end]


@needs_anarci
def test_the_shipped_example_positions_are_what_anarci_detects():
    """examples/run_proteinhunters.py hard-codes these so it runs without ANARCI."""
    import importlib.util
    from pathlib import Path

    runner = (
        Path(__file__).resolve().parent.parent / "examples" / "run_proteinhunters.py"
    )
    spec = importlib.util.spec_from_file_location("run_proteinhunters", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    detected, _ = detect_cdr_positions(module.VHH, scheme="imgt")
    assert module.CDR_POSITIONS == detected
