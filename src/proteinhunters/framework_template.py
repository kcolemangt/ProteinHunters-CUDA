"""Parent-framework coordinates without CDR atoms or antigen pose information."""

import hashlib
import math
from pathlib import Path

import gemmi

from proteinhunters.model_catalog import COMPANIONS, MODELS

# Native folding supports template features independently of gradient design.
# ESMFold2's companion trunk does not consume structural templates.
FRAMEWORK_TEMPLATE_MODELS = frozenset(MODELS) - COMPANIONS.keys()


def mask_template_entry(entry, sequence, cdrs):
    """Rebuild a saved sparse template, retaining only mapped framework atoms.

    Use its explicit residue mapping rather than realigning a compact scaffold
    against newly designed loops. Unmapped residues and source metadata are never
    copied into the validator input.
    """
    query = entry["queryIndices"]
    reference = entry["templateIndices"]
    if (
        len(query) != len(reference)
        or len(set(query)) != len(query)
        or len(set(reference)) != len(reference)
        or any(type(i) is not int or not 0 <= i < len(sequence) for i in query)
    ):
        raise ValueError("Invalid framework template residue mapping")
    structure = gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )
    if len(structure) != 1 or len(structure[0]) != 1:
        raise ValueError("Saved framework template must contain one model and chain")
    residues = list(structure[0][0])
    if any(type(i) is not int or not 0 <= i < len(residues) for i in reference):
        raise ValueError("Invalid framework template residue mapping")
    masked = gemmi.Structure()
    masked.name = "framework"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    positions = []
    for q, t in sorted(zip(query, reference)):
        if q in cdrs:
            continue
        residue = residues[t]
        if residue.name != gemmi.expand_one_letter(sequence[q], gemmi.ResidueKind.AA):
            raise ValueError(
                f"Template framework identity differs at query position {q + 1}"
            )
        if not {"N", "CA", "C"} <= {a.name for a in residue}:
            raise ValueError("Saved framework residue lacks backbone atoms")
        clean = residue.clone()
        clean.seqid = gemmi.SeqId(len(positions) + 1, " ")
        clean.label_seq = len(positions) + 1
        for atom in clean:
            if not all(math.isfinite(v) for v in (atom.pos.x, atom.pos.y, atom.pos.z)):
                raise ValueError("Framework template contains nonfinite coordinates")
        chain.add_residue(clean)
        positions.append(q)
    if len(positions) < 3:
        raise ValueError(
            "Framework template needs at least three aligned framework residues"
        )
    model.add_chain(chain)
    masked.add_model(model)
    masked.setup_entities()
    return {
        "mmcif": masked.make_mmcif_document().as_string(),
        "queryIndices": positions,
        "templateIndices": list(range(len(positions))),
    }


def framework_template(path, sequence, cdrs, *, chain=None, positions=None):
    """Build one chain-A template, aligning the parent before removing its CDRs.

    Indices refer to the full query and the compact, freshly numbered template.
    Framework identities must agree with the parent; missing residues remain
    untemplated. The returned mmCIF contains no CDR atoms, other chains or source
    metadata. Designed CDR sequences can therefore reuse it without stale loops.
    """
    if not sequence or any(letter not in "ACDEFGHIKLMNPQRSTVWY" for letter in sequence):
        raise ValueError("Parent sequence must contain standard amino acids")
    cdrs = set(cdrs)
    if not cdrs or not cdrs < set(range(len(sequence))):
        raise ValueError("CDR positions must leave a nonempty framework")
    allowed = set(range(len(sequence))) if positions is None else set(positions)
    if not allowed or not allowed <= set(range(len(sequence))):
        raise ValueError(
            "Framework template positions must lie within the parent sequence"
        )
    source = Path(path)
    structure = gemmi.read_structure(str(source))
    if len(structure) != 1:
        raise ValueError("Framework template must contain exactly one model")
    chains = {
        item.name: [
            residue
            for residue in item
            if gemmi.find_tabulated_residue(residue.name).is_amino_acid()
        ]
        for item in structure[0]
    }
    chains = {name: residues for name, residues in chains.items() if residues}
    if chain is None:
        if len(chains) != 1:
            raise ValueError(
                "Select --framework-template-chain for a multichain structure"
            )
        chain = next(iter(chains))
    if chain not in chains:
        raise ValueError(f"No protein template chain {chain!r}")
    residues = chains[chain]
    letters = [
        gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in residues
    ]
    if any(
        len(letter) != 1 or letter not in "ACDEFGHIKLMNPQRSTVWY" for letter in letters
    ) or any(
        residue.name != gemmi.expand_one_letter(letter, gemmi.ResidueKind.AA)
        for residue, letter in zip(residues, letters)
    ):
        raise ValueError("Framework template requires standard amino acids")
    alignment = gemmi.align_string_sequences(
        list(sequence), letters, [], gemmi.AlignmentScoring()
    )
    query = alignment.add_gaps(sequence, 1)
    reference = alignment.add_gaps("".join(letters), 2)
    masked = gemmi.Structure()
    masked.name = "framework"
    model = gemmi.Model("1")
    kept = gemmi.Chain("A")
    positions = []
    q, t = -1, -1
    for a, b in zip(query, reference):
        q += a != "-"
        t += b != "-"
        if a == "-" or b == "-" or q in cdrs or q not in allowed:
            continue
        if a != b:
            raise ValueError(
                f"Template framework identity differs at query position {q + 1}: {b} != {a}"
            )
        residue = residues[t]
        backbone = {atom.name for atom in residue if atom.name in {"N", "CA", "C"}}
        if backbone != {"N", "CA", "C"}:
            continue
        clean = gemmi.Residue()
        clean.name = residue.name
        clean.seqid = gemmi.SeqId(len(positions) + 1, " ")
        clean.label_seq = len(positions) + 1
        clean.het_flag = "A"
        seen = set()
        for atom in residue:
            if atom.name in seen or atom.element.is_hydrogen:
                continue
            if not all(math.isfinite(v) for v in (atom.pos.x, atom.pos.y, atom.pos.z)):
                raise ValueError("Framework template contains nonfinite coordinates")
            copied = atom.clone()
            copied.altloc = "\0"
            clean.add_atom(copied)
            seen.add(atom.name)
        kept.add_residue(clean)
        positions.append(q)
    if len(positions) < 3:
        raise ValueError(
            "Framework template needs at least three aligned residues with N/CA/C atoms"
        )
    model.add_chain(kept)
    masked.add_model(model)
    masked.setup_entities()
    # Boltz-2 aligns a template through its sequence record, so write one for the kept residues.
    for entity in masked.entities:
        entity.full_sequence = [residue.name for residue in kept]
    text = masked.make_mmcif_document().as_string()
    entry = {
        "mmcif": text,
        "queryIndices": positions,
        "templateIndices": list(range(len(positions))),
    }
    info = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "masked_mmcif_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_chain": chain,
        "query_indices": positions,
        "masked_cdr_indices": sorted(cdrs),
        "untemplated_indices": sorted(set(range(len(sequence))) - set(positions)),
        "alignment_cigar": alignment.cigar_str(),
    }
    return entry, info
