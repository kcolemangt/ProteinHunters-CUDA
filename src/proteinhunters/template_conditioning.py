"""Explicit backbone-template transport for native multichain prediction.

Entity JSON templates mask cross-chain features. A complex must instead occupy
one native template slot joined with '+', which retains inter-chain geometry.
"""

import hashlib
import math
from pathlib import Path

import gemmi


def prepare_structural_template(document, specification, output):
    """Write backbone-only, query-indexed chain parts and return native arguments.

    The reference and query must have identical residue counts per chain. Query
    identities replace reference labels so native sequence alignment cannot move
    coordinates when a designer mutates residues. This is explicitly a backbone
    prior; no source side-chain conformation is supplied. Masked query X positions
    keep their X input and use an UNK template label so initial design folds can
    receive geometry without disclosing the reference sequence.
    """
    if any(e.get("protein", {}).get("templates") for e in document["sequences"]):
        raise ValueError(
            "Structural template transport cannot replace entity templates silently"
        )
    text = specification["mmcif"]
    structure = gemmi.make_structure_from_block(
        gemmi.cif.read_string(text).sole_block()
    )
    if len(structure) != 1:
        raise ValueError("Structural template requires exactly one model")
    mapping = specification["chain_map"]
    if not mapping or len(set(mapping.values())) != len(mapping):
        raise ValueError("Structural template needs distinct source chains")
    parts, hashes, coverage = [], {}, {}
    index = 0
    for entity in document["sequences"]:
        kind = next(iter(entity))
        protein = entity[kind]
        ids = protein["id"] if isinstance(protein["id"], list) else [protein["id"]]
        for name in ids:
            if name in mapping:
                if kind != "protein":
                    raise ValueError("Structural templates support protein chains only")
                source = mapping[name]
                if source not in [c.name for c in structure[0]]:
                    raise ValueError(f"Missing structural template chain {source}")
                residues = [
                    r
                    for r in structure[0][source]
                    if gemmi.find_tabulated_residue(r.name).is_amino_acid()
                ]
                sequence = protein["sequence"]
                if len(residues) != len(sequence):
                    raise ValueError(
                        f"Structural template chain {name} length differs from query"
                    )
                clean = gemmi.Structure()
                clean.name = "backbone_template"
                model = gemmi.Model("1")
                chain = gemmi.Chain("A")
                for i, (residue, aa) in enumerate(zip(residues, sequence)):
                    if aa not in "ACDEFGHIKLMNPQRSTVWYX":
                        raise ValueError(
                            "Structural template query requires amino acids or masked X positions"
                        )
                    kept = gemmi.Residue()
                    kept.name = (
                        "UNK"
                        if aa == "X"
                        else gemmi.expand_one_letter(aa, gemmi.ResidueKind.AA)
                    )
                    kept.seqid = gemmi.SeqId(i + 1, " ")
                    kept.label_seq = i + 1
                    kept.het_flag = "A"
                    seen = set()
                    allowed = {"N", "CA", "C", "O"} | ({"CB"} if aa != "G" else set())
                    for atom in residue:
                        if atom.name not in allowed or atom.name in seen:
                            continue
                        if not all(
                            math.isfinite(v)
                            for v in (atom.pos.x, atom.pos.y, atom.pos.z)
                        ):
                            raise ValueError(
                                "Structural template contains nonfinite coordinates"
                            )
                        copied = atom.clone()
                        copied.altloc = "\0"
                        kept.add_atom(copied)
                        seen.add(atom.name)
                    if not {"N", "CA", "C"} <= seen:
                        raise ValueError("Structural template lacks backbone atoms")
                    chain.add_residue(kept)
                model.add_chain(chain)
                clean.add_model(model)
                clean.setup_entities()
                path = Path(output) / f"structural-template-{index}.cif"
                raw = clean.make_mmcif_document().as_string()
                path.write_text(raw)
                parts.append(f"{path}:A@{index}")
                hashes[name] = hashlib.sha256(raw.encode()).hexdigest()
                coverage[name] = len(sequence)
            index += 1
    if not parts:
        raise ValueError("Structural template has no mapped query chains")
    joiner = "+" if specification["inter_chain"] else "&"
    return ["--template=" + joiner.join(parts)], {
        "source_mmcif_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "chain_map": mapping,
        "inter_chain_geometry": bool(specification["inter_chain"]),
        "prepared_chain_sha256": hashes,
        "coverage": coverage,
        "representation": "backbone and available CB; query identities; masked X template labels use UNK; fixed residue-index mapping",
    }
