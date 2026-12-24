"""Fixed-framework alignments for CDR-only sequence design.

Only the current query carries CDR residues. Homolog rows contain information
at protected positions, so refreshing the query never implies homologous CDRs
for a newly designed sequence. Insertions are removed consistently before use.
"""

from proteinhunters.msa import validate_a3m


def aligned_records(text, sequence):
    """Read validated A3M records as aligned strings, without insertion letters."""
    validate_a3m(text, sequence)
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            records.append([line, ""])
        else:
            records[-1][1] += "".join(c for c in line if not c.islower() and c != ".")
    return records


def render(records):
    return "\n".join(part for record in records for part in record) + "\n"


def framework_alignment(text, sequence, protected_positions):
    """Keep homolog residues only in an explicit, zero-based protected mask."""
    positions = set(protected_positions)
    if not positions or not positions <= set(range(len(sequence))):
        raise ValueError("Framework positions must be nonempty and within the sequence")
    records = aligned_records(text, sequence)
    if len(records) < 2:
        raise ValueError("Framework MSA requires at least one homolog")
    masked = [[">query", sequence]]
    for header, row in records[1:]:
        row = "".join(aa if i in positions else "-" for i, aa in enumerate(row))
        if set(row) != {"-"}:
            masked.append([header, row])
    if len(masked) < 2:
        raise ValueError("Framework MSA has no homolog framework coverage")
    return render(masked)


def refresh_query(text, previous, sequence):
    """Refresh only columns with no homolog information; refuse stale conditioning."""
    if len(sequence) != len(previous):
        raise ValueError("Framework MSA cannot follow a binder length change")
    records = aligned_records(text, previous)
    changed = [i for i, (old, new) in enumerate(zip(previous, sequence)) if old != new]
    if any(row[i] != "-" for _, row in records[1:] for i in changed):
        raise ValueError("A changed binder position carries homolog MSA information")
    records[0] = [">query", sequence]
    result = render(records)
    validate_a3m(result, sequence)
    return result
