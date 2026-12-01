"""Retain experimentally resolved CA mappings for native antibody pose controls."""

import argparse
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters.native import sha256
from tools.benchmark_complex_conditioning import read, save


def references(fixtures, structures):
    rows = {}
    for case in fixtures["controls"]:
        reference = case.get("reference")
        if not reference or not case.get("target"):
            continue
        path = structures / (reference["pdb"] + ".cif")
        if sha256(path) != reference["source_sha256"]:
            raise ValueError("Experimental reference source hash changed")
        structure = gemmi.read_structure(str(path))
        entity = next(
            e
            for e in structure.entities
            if e.full_sequence
            and gemmi.one_letter_code(e.full_sequence) == case["target"]
        )
        choices = []
        for subchain in entity.subchains:
            indices, xyz = [], []
            for chain in structure[0]:
                for residue in chain:
                    if residue.subchain != subchain or residue.label_seq is None:
                        continue
                    atoms = [a for a in residue if a.name == "CA"]
                    if not atoms:
                        continue
                    index = residue.label_seq - 1
                    if not 0 <= index < len(case["target"]):
                        raise ValueError("Experimental target mapping outside query")
                    indices.append(index)
                    xyz.append([atoms[0].pos.x, atoms[0].pos.y, atoms[0].pos.z])
            distances = np.sqrt(
                (
                    (np.asarray(reference["ca"])[:, None] - np.asarray(xyz)[None]) ** 2
                ).sum(-1)
            )
            choices.append(
                (
                    int((distances < 8).sum()),
                    -float(distances.min()),
                    subchain,
                    indices,
                    xyz,
                )
            )
        contacts, _, subchain, indices, xyz = max(choices)
        rows[case["name"]] = {
            "pdb": reference["pdb"],
            "source_sha256": reference["source_sha256"],
            "source_url": reference["source_url"],
            "binder_sequence": case["sequence"],
            "target_sequence": case["target"],
            "binder_indices": reference["indices"],
            "binder_ca": reference["ca"],
            "target_indices": indices,
            "target_ca": xyz,
            "target_label_subchain": subchain,
            "target_selection": "Most CA pairs within 8 Angstrom of the declared antibody copy; minimum distance breaks ties",
            "reference_ca_contact_pairs_8A": contacts,
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--structures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite reference mappings")
    save(args.output, references(read(args.fixtures), args.structures))


if __name__ == "__main__":
    main()
