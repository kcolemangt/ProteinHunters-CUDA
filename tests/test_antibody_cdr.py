"""ANARCI CDR auto-detection, including the case where ANARCI is absent."""

import sys
import types

from proteinhunters.antibody import IMGT_CDRS

VHH = "ACDEFGHIKLMNPQRSTVWY" * 6


def test_imgt_ranges_match_the_reference_definitions():
    assert IMGT_CDRS == (("CDR1", 27, 38), ("CDR2", 56, 65), ("CDR3", 105, 117))


def test_absent_anarci_is_reported_not_raised(monkeypatch):
    """A missing optional dependency must degrade to the explicit flag, never crash."""
    monkeypatch.setitem(sys.modules, "anarci", None)
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: False)
    ranges, reason = ab.detect_cdr_positions(VHH)
    assert ranges is None
    assert "not importable" in reason


def _fake_anarci(domains, details=None):
    """A stub shaped like run_anarci's return, so the mapping is tested without HMMER.

    ANARCI returns None in the numbering slot when it recognises nothing, and a LIST of
    domains otherwise - one entry for a VHH, two for an scFv.
    """
    module = types.ModuleType("anarci")
    if domains is None:
        numbered, detail_rows = [None], [None]
    else:
        if domains and not isinstance(domains[0], list):
            domains = [domains]
        rows = (
            list(details)
            if isinstance(details, list)
            else [dict(details or {}) for _ in domains]
        )

        rows = [dict(r) for r in rows]
        for r in rows:
            r.setdefault("query_start", 0)
        detail_rows = [rows]
        numbered = [[(d, 0, 0) for d in domains]]

    def run_anarci(sequences, scheme="imgt", **kwargs):
        return None, numbered, detail_rows, None

    module.run_anarci = run_anarci
    return module


def test_imgt_numbering_is_mapped_back_to_sequence_indices(monkeypatch):
    """IMGT position != sequence index; that is the whole point of detecting them."""

    numbering = (
        [((n, " "), "A") for n in range(24, 27)]
        + [((27, " "), "G"), ((28, " "), "R"), ((29, " "), "-"), ((38, " "), "T")]
        + [((n, " "), "K") for n in range(56, 58)]
        + [((105, " "), "C"), ((117, " "), "W")]
    )
    monkeypatch.setitem(
        sys.modules,
        "anarci",
        _fake_anarci(numbering, {"chain_type": "H", "species": "alpaca"}),
    )
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    ranges, info = ab.detect_cdr_positions("IGNORED")
    assert ranges == "4-6,7-8,9-10"
    assert info["chain_type"] == "H" and info["species"] == "alpaca"

    assert info["numbered_residues"] == 10


def test_a_missing_cdr_is_reported_rather_than_guessed(monkeypatch):
    numbering = [((n, " "), "A") for n in range(27, 39)]
    monkeypatch.setitem(sys.modules, "anarci", _fake_anarci(numbering))
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    ranges, reason = ab.detect_cdr_positions("IGNORED")
    assert ranges is None
    assert "56-65" in reason


def test_an_unrecognised_sequence_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "anarci", _fake_anarci(None))
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    ranges, reason = ab.detect_cdr_positions("IGNORED")
    assert ranges is None
    assert "did not recognise" in reason


def _domain(start_index, chain):
    """A minimal numbering covering all three IMGT CDRs, offset by start_index."""
    del start_index, chain
    return (
        [((27, " "), "G"), ((38, " "), "A")]
        + [((56, " "), "K"), ((65, " "), "T")]
        + [((105, " "), "C"), ((117, " "), "W")]
    )


def test_one_domain_is_a_vhh_and_two_is_an_scfv(monkeypatch):
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)

    monkeypatch.setitem(
        sys.modules, "anarci", _fake_anarci([_domain(0, "H")], [{"chain_type": "H"}])
    )
    domains, why = ab.detect_domains("X")
    assert why is None and len(domains) == 1
    assert ab.domain_kind(domains) == "vhh"

    monkeypatch.setitem(
        sys.modules,
        "anarci",
        _fake_anarci(
            [_domain(0, "H"), _domain(6, "K")],
            [
                {"chain_type": "H", "query_start": 0},
                {"chain_type": "K", "query_start": 20},
            ],
        ),
    )
    domains, why = ab.detect_domains("X")
    assert why is None and len(domains) == 2
    assert ab.domain_kind(domains) == "scfv"


def test_scfv_second_domain_is_offset_past_the_first(monkeypatch):
    """Per-domain spans must index the whole sequence, not restart at 1."""
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "anarci",
        _fake_anarci(
            [_domain(0, "H"), _domain(6, "K")],
            [
                {"chain_type": "H", "query_start": 0},
                {"chain_type": "K", "query_start": 20},
            ],
        ),
    )
    domains, _ = ab.detect_domains("X")
    first, second = domains
    assert first["cdrs"]["CDR1"] == (1, 2)

    assert second["cdrs"]["CDR1"] == (21, 22)
    assert max(first["cdrs"]["CDR3"]) < min(second["cdrs"]["CDR1"])


def test_scfv_ranges_cover_all_six_cdrs_and_carry_chain_prefixed_keys(monkeypatch):
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "anarci",
        _fake_anarci(
            [_domain(0, "H"), _domain(6, "K")],
            [
                {"chain_type": "H", "query_start": 0},
                {"chain_type": "K", "query_start": 20},
            ],
        ),
    )
    ranges, info = ab.detect_cdr_positions("X")
    assert len(ranges.split(",")) == 6
    assert info["kind"] == "scfv" and info["domains"] == 2
    assert info["chain_types"] == ["H", "K"]
    assert set(info["labelled"]) == {
        "H_CDR1",
        "H_CDR2",
        "H_CDR3",
        "K_CDR1",
        "K_CDR2",
        "K_CDR3",
    }


def test_vhh_info_still_reports_one_domain(monkeypatch):
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    monkeypatch.setitem(
        sys.modules, "anarci", _fake_anarci([_domain(0, "H")], [{"chain_type": "H"}])
    )
    ranges, info = ab.detect_cdr_positions("X")
    assert len(ranges.split(",")) == 3
    assert info["kind"] == "vhh" and info["domains"] == 1


def test_a_domain_without_query_start_is_refused_not_guessed(monkeypatch):
    """Accumulating residue counts instead would put scFv light CDRs in framework."""
    import proteinhunters.antibody as ab

    monkeypatch.setattr(ab, "anarci_available", lambda: True)
    module = _fake_anarci([_domain(0, "H")], [{"chain_type": "H"}])
    original = module.run_anarci

    def without_start(sequences, scheme="imgt", **kwargs):
        _, numbered, details, _ = original(sequences, scheme=scheme, **kwargs)
        for row in details[0]:
            row.pop("query_start", None)
        return None, numbered, details, None

    module.run_anarci = without_start
    monkeypatch.setitem(sys.modules, "anarci", module)
    domains, reason = ab.detect_domains("X")
    assert domains == []
    assert "query_start" in reason
