"""Partial diffusion coordinate extraction for cf-af3."""

from __future__ import annotations

import hashlib
from pathlib import Path


def _entity_chain_ids(entity: dict) -> tuple[str, list[str], int]:
    """Return (kind, chain_ids, token_count_per_chain) for an AF3 sequence entry."""
    for kind in ("protein", "dna", "rna"):
        if kind in entity:
            entry = entity[kind]
            ids = entry.get("id")
            chain_ids = [ids] if isinstance(ids, str) else list(ids or [])
            return kind, chain_ids, len(entry["sequence"])
    if "ligand" in entity:
        entry = entity["ligand"]
        ids = entry.get("id")
        chain_ids = [ids] if isinstance(ids, str) else list(ids or [])
        return "ligand", chain_ids, 0
    return "other", [], 0


def write_partial_diffusion_coords(
    document: dict,
    structure_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Extract heavy-atom coordinates matching an AF3 job into cf-af3's partial-coords format.

    Each line is either:
      - ``<token_index> <atom_name> <x> <y> <z>`` for polymer residues, or
      - ``-<asym_id> <atom_name> <x> <y> <z>`` for small-molecule ligands.

    Chains in ``structure_path`` are matched to ``document["sequences"]`` by chain ID
    (falling back to positional order when IDs do not match). Unmatched or extra atoms
    are ignored gracefully so partial diffusion works seamlessly across mutated sequences.
    """
    import gemmi

    source = Path(structure_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Partial diffusion structure not found: {source}")
    structure = gemmi.read_structure(str(source))
    if len(structure) == 0:
        raise ValueError(f"Partial diffusion structure has no models: {source}")
    model = structure[0]
    chains_by_id = {chain.name: chain for chain in model}
    chain_list = list(model)

    lines: list[str] = []
    matched_chains: list[str] = []
    token_offset = 0
    asym_id = 0
    chain_pos = 0

    for entity in document.get("sequences", []):
        kind, chain_ids, length = _entity_chain_ids(entity)
        for cid in chain_ids:
            asym_id += 1
            chain = chains_by_id.get(cid)
            if chain is None and chain_pos < len(chain_list):
                chain = chain_list[chain_pos]
            chain_pos += 1
            if chain is None:
                token_offset += length
                continue
            if kind in ("protein", "dna", "rna"):
                polymer = chain.get_polymer()
                residues = list(polymer) if len(polymer) > 0 else list(chain)
                count = min(length, len(residues))
                chain_atoms = 0
                for idx in range(count):
                    residue = residues[idx]
                    seen: set[str] = set()
                    for atom in residue:
                        if atom.is_hydrogen():
                            continue
                        name = atom.name.strip()
                        if not name or name in seen:
                            continue
                        seen.add(name)
                        pos = atom.pos
                        lines.append(
                            f"{token_offset + idx} {name} {pos.x:.4f} {pos.y:.4f} {pos.z:.4f}"
                        )
                        chain_atoms += 1
                if chain_atoms:
                    matched_chains.append(cid)
                token_offset += length
            elif kind == "ligand":
                ligands = list(chain.get_ligands())
                residues = ligands if ligands else list(chain)
                chain_atoms = 0
                seen_lig: set[str] = set()
                for residue in residues:
                    for atom in residue:
                        if atom.is_hydrogen():
                            continue
                        name = atom.name.strip()
                        if not name or name in seen_lig:
                            continue
                        seen_lig.add(name)
                        pos = atom.pos
                        lines.append(
                            f"{-asym_id} {name} {pos.x:.4f} {pos.y:.4f} {pos.z:.4f}"
                        )
                        chain_atoms += 1
                if chain_atoms:
                    matched_chains.append(cid)

    if len(lines) < 3:
        raise ValueError(
            f"Partial diffusion structure {source} matched only {len(lines)} atoms "
            "(need at least 3)"
        )

    out = Path(output_path)
    out.write_text("\n".join(lines) + "\n")
    return {
        "structure": str(source),
        "structure_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "coords_file": str(out),
        "atoms": len(lines),
        "chains": matched_chains,
    }
