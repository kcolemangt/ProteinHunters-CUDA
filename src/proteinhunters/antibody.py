"ANARCI-backed CDR detection, optional by design."

IMGT_CDRS = (("CDR1", 27, 38), ("CDR2", 56, 65), ("CDR3", 105, 117))

CDR_NAMES = tuple(name for name, _s, _e in IMGT_CDRS)

_KABAT_LIGHT = (("CDR1", 24, 34), ("CDR2", 50, 56), ("CDR3", 89, 97))
_CHOTHIA_HEAVY = (("CDR1", 26, 32), ("CDR2", 52, 56), ("CDR3", 95, 102))

# CDR boundaries are defined IN the numbering they belong to, so the table has to
# be read with the scheme ANARCI was asked for. IMGT 105-117 is CDR3 in IMGT
# numbering and framework 4 in Kabat numbering: applying the IMGT row to a Kabat
# chain selects QGTQVTVSS rather than the loop. IMGT alone is chain-independent;
# Kabat and Chothia number heavy and light chains differently.
SCHEME_CDRS = {
    "imgt": {"H": IMGT_CDRS, "L": IMGT_CDRS},
    "kabat": {
        "H": (("CDR1", 31, 35), ("CDR2", 50, 65), ("CDR3", 95, 102)),
        "L": _KABAT_LIGHT,
    },
    "chothia": {"H": _CHOTHIA_HEAVY, "L": _KABAT_LIGHT},
    "martin": {"H": _CHOTHIA_HEAVY, "L": _KABAT_LIGHT},
    # North et al. 2011, drawn from structural contacts rather than sequence
    # variability, so the loops are wider than Chothia's on the heavy chain.
    # Defined in Chothia numbering - see NUMBERING_FOR.
    "north": {
        "H": (("CDR1", 23, 35), ("CDR2", 50, 58), ("CDR3", 93, 102)),
        "L": (("CDR1", 24, 34), ("CDR2", 49, 56), ("CDR3", 89, 97)),
    },
}

SCHEMES = tuple(SCHEME_CDRS)

# A CDR definition is written in some numbering, which is not always its own
# name: North's boundaries are Chothia positions. Everything else is read in the
# numbering it is named for.
NUMBERING_FOR = {"north": "chothia"}


def numbering_for(definition):
    """The numbering ANARCI must produce for this CDR definition to be read in."""
    return NUMBERING_FOR.get(definition, definition)


def cdr_bounds(scheme, chain_type):
    """The CDR table for this numbering and chain, or None if unsupported.

    ANARCI's chain type is 'H', 'K' or 'L'; kappa and lambda share boundaries.
    """
    rows = SCHEME_CDRS.get(scheme)
    if rows is None:
        return None
    return rows["H"] if chain_type == "H" else rows["L"]


def anarci_available():
    try:
        import anarci  # noqa: F401
    except Exception:
        return False
    return True


def _domains(sequence, scheme):
    """Every antibody domain ANARCI finds, newest-first in sequence order.

    A VHH gives one domain and an scFv two, which is how the two are told apart -
    the upstream rule is exactly "1 domain -> VHH, >=2 -> scFv".
    """
    from anarci import run_anarci

    _, numbered, details, _ = run_anarci([("query", sequence)], scheme=scheme)
    if not numbered or not numbered[0]:
        return []
    out = []
    for index, entry in enumerate(numbered[0]):
        detail = {}
        try:
            detail = details[0][index] or {}
        except Exception:
            detail = {}
        out.append((entry[0], detail))
    return out


def _spans_for(numbering, offset, bounds):
    """CDR spans as 1-based inclusive indices into the ORIGINAL sequence.

    ANARCI numbers in the scheme's space, which is not the sequence's indexing:
    insertions and deletions mean IMGT 105 is rarely residue 105. `bounds` must be
    the CDR table for THAT scheme and chain - see `cdr_bounds`. `offset` is ANARCI's
    `query_start`: where this domain begins in the ORIGINAL sequence. Accumulating
    the previous domains' residue counts instead is WRONG for an scFv because it
    omits the LINKER - on a (G4S)3-linked VH+VL the light-chain CDRs then come out
    ~16 residues early and land in framework.
    """
    index = 0
    at = {}
    for (position, _insertion), residue in numbering:
        if residue == "-":
            continue
        index += 1
        at.setdefault(position, []).append(index + offset)
    spans = {}
    for name, start, end in bounds:
        hit = [
            i
            for position, indices in at.items()
            if start <= position <= end
            for i in indices
        ]
        if not hit:
            return None, index, f"no residues numbered {start}-{end} for {name}"
        spans[name] = (min(hit), max(hit))
    return spans, index, None


def detect_domains(sequence, scheme="imgt"):
    """Per-domain CDR spans. Returns (domains, reason); domains is [] on failure.

    Each domain is {'chain_type', 'species', 'cdrs': {'CDR1': (a, b), ...}, 'residues'}.
    Chain type is ANARCI's 'H', 'K' or 'L', which is what the upstream chain-prefixed
    keys (`H_CDR1`, `K_CDR3`) are built from.

    `scheme` is the CDR DEFINITION. ANARCI is asked for whichever numbering that
    definition is written in, which is the definition's own name except for
    'north', written in Chothia positions. The spans returned are sequence
    indices either way, so the numbering never reaches the caller.
    """
    if scheme not in SCHEME_CDRS:
        return [], (
            f"no CDR boundaries defined for numbering scheme {scheme!r}; "
            f"choose from {', '.join(SCHEMES)}"
        )
    if not anarci_available():
        return [], "ANARCI is not importable in this environment"
    try:
        found = _domains(sequence, numbering_for(scheme))
    except Exception as error:
        return [], f"ANARCI failed: {error}"
    if not found:
        return [], "ANARCI did not recognise this sequence as an antibody domain"
    out = []
    for numbering, detail in found:
        start_at = detail.get("query_start")
        if start_at is None:
            return [], (
                f"domain {len(out) + 1}: ANARCI gave no query_start, so its "
                "position in the sequence is unknown"
            )
        chain_type = detail.get("chain_type")
        bounds = cdr_bounds(scheme, chain_type)
        if bounds is None:
            return [], (
                f"domain {len(out) + 1}: no CDR boundaries for scheme "
                f"{scheme!r}, chain {chain_type!r}"
            )
        spans, residues, why = _spans_for(numbering, int(start_at), bounds)
        if why:
            return [], f"domain {len(out) + 1}: {why}"
        out.append(
            {
                "chain_type": chain_type,
                "species": detail.get("species"),
                "cdrs": spans,
                "residues": residues,
                "query_start": int(start_at),
                "query_end": detail.get("query_end"),
            }
        )
    return out, None


def domain_kind(domains):
    """The upstream rule: one domain is a VHH, two or more an scFv."""
    if not domains:
        return None
    return "vhh" if len(domains) == 1 else "scfv"


def detect_cdr_positions(sequence, scheme="imgt"):
    """`--cdr-positions`-style 1-based inclusive ranges over THIS sequence.

    ANARCI numbers a sequence in IMGT space, which is not the sequence's own indexing:
    insertions and deletions mean IMGT position 105 is rarely residue 105. The ranges
    returned here are indices into `sequence`, so they can be passed straight to
    `antibody_mask` without the caller re-deriving anything.

    Returns (ranges_string, info) or (None, reason).
    """
    domains, why = detect_domains(sequence, scheme)
    if why:
        return None, why
    spans = [domain["cdrs"][name] for domain in domains for name in CDR_NAMES]
    info = {
        "scheme": scheme,
        "definition": scheme,
        "numbering": numbering_for(scheme),
        "kind": domain_kind(domains),
        "domains": len(domains),
        "chain_type": domains[0]["chain_type"],
        "chain_types": [d["chain_type"] for d in domains],
        "species": domains[0]["species"],
        "numbered_residues": sum(d["residues"] for d in domains),
        "labelled": {
            f"{d['chain_type']}_{name}": d["cdrs"][name]
            for d in domains
            for name in CDR_NAMES
        },
    }
    return ",".join(f"{a}-{b}" for a, b in spans), info
