"""Portable structural design requirements shared by generation and assessment.

Residue numbers are one-based sequence positions within the named chain, not
PDB author numbering. Native gradient losses use distogram representative atoms;
acceptance uses actual heavy-atom contacts and aligned N/CA/C motif coordinates.
Neither test substitutes for experimental binding validation.
"""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import gemmi
import numpy as np

AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def positions(text):
    """Expand ordered one-based intervals and reject overlaps or invalid indices."""
    result = []
    for part in text.split(","):
        match = re.fullmatch(r"\s*([1-9]\d*)(?:-([1-9]\d*))?\s*", part)
        if match is None:
            raise ValueError(
                "Positions must be one-based indices/ranges, such as 5-8,12"
            )
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first or last - first > 100000:
            raise ValueError("Invalid residue interval")
        result.extend(range(first, last + 1))
    if not result or len(set(result)) != len(result):
        raise ValueError("Residue positions must be nonempty and nonoverlapping")
    return tuple(result)


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")


def _residues(structure, chain):
    if len(structure) != 1 or chain not in [c.name for c in structure[0]]:
        raise ValueError(f"Expected one structure model containing chain {chain!r}")
    return [r for r in structure[0][chain] if not r.is_water()]


def _atom(residue, name):
    atoms = [atom for atom in residue if atom.name == name]
    if not atoms:
        raise ValueError(f"Residue {residue.seqid} lacks required atom {name}")
    atom = max(atoms, key=lambda atom: (atom.occ, atom.altloc in ("\0", "A")))
    point = (atom.pos.x, atom.pos.y, atom.pos.z)
    if not np.isfinite(point).all():
        raise ValueError("Nonfinite structural requirement coordinates")
    return point


def _aligned_rmsd(mobile, reference):
    x, y = np.asarray(mobile, dtype=float), np.asarray(reference, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError(
            "Motif RMSD needs matching coordinates for at least three atoms"
        )
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    u, _, vh = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(np.mean(np.sum((x @ (u @ vh) - y) ** 2, axis=1))))


def chain_contact_distance(path, target_chains):
    """Minimum heavy-atom distance from binder A to an antigen group."""
    structure = gemmi.read_structure(str(path))

    def coordinates(chains):
        return np.asarray(
            [
                (atom.pos.x, atom.pos.y, atom.pos.z)
                for chain in chains
                for residue in _residues(structure, chain)
                for atom in residue
                if not atom.element.is_hydrogen
            ],
            dtype=float,
        ).reshape(-1, 3)

    binder, target = coordinates(("A",)), coordinates(target_chains)
    if (
        not len(binder)
        or not len(target)
        or not np.isfinite(binder).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Interface assessment needs finite heavy atoms on both sides")
    minimum = math.inf
    for start in range(0, len(binder), 128):
        for offset in range(0, len(target), 1024):
            distances = (
                binder[start : start + 128, None] - target[None, offset : offset + 1024]
            )
            minimum = min(minimum, float(np.min(np.sum(distances**2, axis=-1))))
    return math.sqrt(minimum)


def native_token_layout(job, archive, *, ef2):
    n = archive.metadata("meta/tokens" if ef2 else "batch.tokens")
    asym = archive.tensor("asym_id" if ef2 else "batch.asymId", "i", n)
    return {
        body["id"]: (kind, np.flatnonzero(asym == index + (0 if ef2 else 1)).tolist())
        for index, entity in enumerate(job["sequences"])
        for kind, body in entity.items()
    }


@dataclass(frozen=True)
class Residue:
    chain: str
    position: int

    @classmethod
    def parse(cls, text):
        match = re.fullmatch(r"([A-Za-z0-9_]+):([1-9]\d*)", text.strip())
        if match is None:
            raise ValueError("A residue must be CHAIN:POSITION, such as B:25")
        return cls(match[1], int(match[2]))


@dataclass(frozen=True)
class Contact:
    binder: Residue
    target: Residue
    distance: float

    @classmethod
    def parse(cls, text):
        try:
            ends, distance = text.rsplit("@", 1)
            a, b = [Residue.parse(part) for part in ends.split(",")]
            distance = float(distance)
        except (ValueError, TypeError) as error:
            raise ValueError(
                "A contact must be A:10,B:25@8 (distance in angstroms)"
            ) from error
        if b.chain == "A":
            a, b = b, a
        if a.chain != "A" or b.chain == "A":
            raise ValueError("A contact must connect binder A to a target chain")
        _positive(distance, "Contact distance")
        return cls(a, b, distance)


@dataclass(frozen=True)
class Pocket:
    chain: str
    positions: tuple
    distance: float

    @classmethod
    def parse(cls, text):
        try:
            selection, distance = text.rsplit("@", 1)
            chain, span = selection.split(":", 1)
            selected = positions(span)
            distance = float(distance)
        except (ValueError, TypeError) as error:
            raise ValueError(
                "A pocket must be B:20-25,30@8 (distance in angstroms)"
            ) from error
        if chain == "A" or not re.fullmatch(r"[A-Za-z0-9_]+", chain):
            raise ValueError("A pocket must select a target chain, not binder A")
        _positive(distance, "Pocket distance")
        return cls(chain, selected, distance)


@dataclass(frozen=True)
class Motif:
    positions: tuple
    identities: tuple
    backbone: tuple
    representatives: tuple
    source_sha256: str
    rmsd_threshold: float = 2.0
    distance_tolerance: float = 1.5

    @classmethod
    def read(
        cls, path, chain, source_positions, binder_positions, *, rmsd=2.0, tolerance=1.5
    ):
        _positive(rmsd, "Motif RMSD threshold")
        _positive(tolerance, "Motif distance tolerance")
        selected = positions(source_positions)
        destination = positions(binder_positions or source_positions)
        if len(selected) != len(destination):
            raise ValueError(
                "Source and binder motif selections must have equal lengths"
            )
        path = Path(path)
        residues = _residues(gemmi.read_structure(str(path)), chain)
        if max(selected) > len(residues):
            raise ValueError("Motif source position exceeds the selected chain")
        identities, backbone, representatives = [], [], []
        for index in selected:
            residue = residues[index - 1]
            letter = gemmi.find_tabulated_residue(residue.name).one_letter_code
            if letter not in AA20:
                raise ValueError("A motif must contain canonical amino acids")
            identities.append(letter)
            backbone.extend(_atom(residue, name) for name in ("N", "CA", "C"))
            representatives.append(_atom(residue, "CA" if letter == "G" else "CB"))
        return cls(
            destination,
            tuple(identities),
            tuple(backbone),
            tuple(representatives),
            hashlib.sha256(path.read_bytes()).hexdigest(),
            rmsd,
            tolerance,
        )

    @property
    def fixed(self):
        return {
            position - 1: aa for position, aa in zip(self.positions, self.identities)
        }

    def assess(self, structure):
        residues = _residues(structure, "A")
        if max(self.positions) > len(residues):
            raise ValueError("Folded binder is missing a motif residue")
        observed, coordinates = [], []
        for position in self.positions:
            residue = residues[position - 1]
            observed.append(gemmi.find_tabulated_residue(residue.name).one_letter_code)
            coordinates.extend(_atom(residue, name) for name in ("N", "CA", "C"))
        rmsd = _aligned_rmsd(coordinates, self.backbone)
        identities_passed = tuple(observed) == tuple(self.identities)
        return {
            "kind": "motif",
            "rmsd_angstrom": rmsd,
            "threshold_angstrom": self.rmsd_threshold,
            "identities_preserved": identities_passed,
            "passed": identities_passed and rmsd <= self.rmsd_threshold,
            "penalty": max(0.0, rmsd / self.rmsd_threshold - 1)
            + (0 if identities_passed else 1),
        }


def _distance(structure, a, b):
    def coordinates(ref):
        residues = _residues(structure, ref.chain)
        if not 1 <= ref.position <= len(residues):
            raise ValueError(
                f"Folded chain {ref.chain} is missing position {ref.position}"
            )
        values = [
            (atom.pos.x, atom.pos.y, atom.pos.z)
            for atom in residues[ref.position - 1]
            if not atom.is_hydrogen()
        ]
        if not values or not np.isfinite(values).all():
            raise ValueError("Contact selection has missing or nonfinite heavy atoms")
        return np.asarray(values)

    x, y = coordinates(a), coordinates(b)
    return float(np.sqrt(np.min(np.sum((x[:, None] - y[None, :]) ** 2, axis=-1))))


@dataclass(frozen=True)
class Requirements:
    motif: object = None
    contacts: tuple = ()
    pockets: tuple = ()
    weight: float = 1.0

    @property
    def active(self):
        return self.motif is not None or bool(self.contacts or self.pockets)

    @property
    def fixed(self):
        return {} if self.motif is None else self.motif.fixed

    def snapshot(self):
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_snapshot(cls, data):
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported design requirements schema")
        motif = data.get("motif")
        if motif is not None:
            motif = Motif(**motif)
            if (
                not motif.positions
                or len(motif.positions) != len(motif.identities)
                or len(set(motif.positions)) != len(motif.positions)
                or len(motif.backbone) != 3 * len(motif.positions)
                or len(motif.representatives) != len(motif.positions)
                or np.asarray(motif.backbone).shape != (3 * len(motif.positions), 3)
                or np.asarray(motif.representatives).shape != (len(motif.positions), 3)
                or any(type(p) is not int or p < 1 for p in motif.positions)
                or any(aa not in AA20 for aa in motif.identities)
                or not np.isfinite(motif.backbone).all()
                or not np.isfinite(motif.representatives).all()
            ):
                raise ValueError("Malformed motif snapshot")
            _positive(motif.rmsd_threshold, "Motif RMSD threshold")
            _positive(motif.distance_tolerance, "Motif distance tolerance")
        contacts = tuple(
            Contact(
                Residue(**item["binder"]), Residue(**item["target"]), item["distance"]
            )
            for item in data.get("contacts", [])
        )
        pockets = tuple(
            Pocket(item["chain"], tuple(item["positions"]), item["distance"])
            for item in data.get("pockets", [])
        )
        result = cls(motif, contacts, pockets, data.get("weight", 1.0))
        _positive(result.weight, "Restraint weight")
        return result

    def validate(self, job):
        _positive(self.weight, "Restraint weight")
        if not self.active:
            return
        entities = {}
        for entity in job["sequences"]:
            chain = next(iter(entity.values()))["id"]
            if not isinstance(chain, str) or chain in entities:
                raise ValueError(
                    "Structural requirements need unique, single chain IDs"
                )
            entities[chain] = entity
        if self.active and "protein" not in entities.get("A", {}):
            raise ValueError(
                "Structural design requirements currently need a protein binder A"
            )

        def resolve(ref):
            if (
                type(ref.position) is not int
                or ref.position < 1
                or ref.chain not in entities
            ):
                raise ValueError(
                    f"Unknown requirement residue {ref.chain}:{ref.position}"
                )
            kind, entity = next(iter(entities[ref.chain].items()))
            length = len(entity["sequence"]) if kind != "ligand" else 1
            if ref.position > length:
                raise ValueError(f"Requirement position exceeds chain {ref.chain}")
            if kind == "ligand" and len(entity.get("ccdCodes", ["smiles"])) != 1:
                raise ValueError(
                    "A ligand requirement needs a single ligand component per chain"
                )

        for contact in self.contacts:
            if contact.binder.chain != "A" or contact.target.chain == "A":
                raise ValueError("Contact must join binder A to a target")
            _positive(contact.distance, "Contact distance")
            resolve(contact.binder)
            resolve(contact.target)
        for pocket in self.pockets:
            if (
                pocket.chain == "A"
                or not pocket.positions
                or len(set(pocket.positions)) != len(pocket.positions)
            ):
                raise ValueError(
                    "Pocket residues must select distinct target positions"
                )
            _positive(pocket.distance, "Pocket distance")
            for position in pocket.positions:
                resolve(Residue(pocket.chain, position))
        if self.motif:
            for position in self.motif.positions:
                resolve(Residue("A", position))
            if len(self.motif.positions) == len(entities["A"]["protein"]["sequence"]):
                raise ValueError(
                    "Motif scaffolding requires mutable binder positions outside the motif"
                )

    def assess(self, path, target_chains):
        structure = gemmi.read_structure(str(path))
        checks = [] if self.motif is None else [self.motif.assess(structure)]
        for contact in self.contacts:
            if contact.target.chain in target_chains:
                distance = _distance(structure, contact.binder, contact.target)
                checks.append(
                    {
                        "kind": "contact",
                        "binder": asdict(contact.binder),
                        "target": asdict(contact.target),
                        "distance_angstrom": distance,
                        "maximum_angstrom": contact.distance,
                        "passed": distance <= contact.distance,
                        "penalty": max(0.0, distance / contact.distance - 1),
                    }
                )
        for pocket in self.pockets:
            if pocket.chain not in target_chains:
                continue
            binder_length = len(_residues(structure, "A"))
            for position in pocket.positions:
                target = Residue(pocket.chain, position)
                distance = min(
                    _distance(structure, Residue("A", i), target)
                    for i in range(1, binder_length + 1)
                )
                checks.append(
                    {
                        "kind": "pocket",
                        "target": asdict(target),
                        "distance_angstrom": distance,
                        "maximum_angstrom": pocket.distance,
                        "passed": distance <= pocket.distance,
                        "penalty": max(0.0, distance / pocket.distance - 1),
                    }
                )
        return {
            "passed": all(check["passed"] for check in checks),
            "checks": checks,
            "penalty": sum(check["penalty"] for check in checks),
        }

    def distance_groups(self, job, archive, *, ef2, bin_centers):
        """Map chain positions to each model's actual token indices."""
        groups, layout = [], native_token_layout(job, archive, ef2=ef2)

        def tokens(ref):
            kind, indices = layout[ref.chain]
            return indices if kind == "ligand" else [indices[ref.position - 1]]

        target_chains = set(layout) - {"A"}
        for contact in self.contacts:
            if contact.target.chain in target_chains:
                groups.append(
                    {
                        "lower": 0.0,
                        "upper": contact.distance,
                        "pairs": [
                            (i, j)
                            for i in tokens(contact.binder)
                            for j in tokens(contact.target)
                        ],
                        "kind": "contact",
                    }
                )
        for pocket in self.pockets:
            if pocket.chain in target_chains:
                for position in pocket.positions:
                    groups.append(
                        {
                            "lower": 0.0,
                            "upper": pocket.distance,
                            "pairs": [
                                (i, j)
                                for i in layout["A"][1]
                                for j in tokens(Residue(pocket.chain, position))
                            ],
                            "kind": "pocket",
                        }
                    )
        if self.motif:
            motif = self.motif
            for a in range(len(motif.positions)):
                for b in range(a + 1, len(motif.positions)):
                    if abs(motif.positions[a] - motif.positions[b]) < 3:
                        continue
                    distance = float(
                        np.linalg.norm(
                            np.asarray(motif.representatives[a])
                            - motif.representatives[b]
                        )
                    )
                    lower = max(
                        0.0,
                        min(
                            distance - motif.distance_tolerance,
                            float(max(bin_centers)) - 1e-4,
                        ),
                    )
                    upper = max(lower + 0.1, distance + motif.distance_tolerance)
                    groups.append(
                        {
                            "lower": lower,
                            "upper": upper,
                            "pairs": [
                                (
                                    tokens(Residue("A", motif.positions[a]))[0],
                                    tokens(Residue("A", motif.positions[b]))[0],
                                )
                            ],
                            "kind": "motif",
                        }
                    )
        counts = {
            kind: sum(group["kind"] == kind for group in groups)
            for kind in {g["kind"] for g in groups}
        }
        for group in groups:
            group["weight"] = self.weight / counts[group["kind"]]
        return groups


def write_distance_groups(path, groups):
    path = Path(path)
    lines = [f"PH_DISTANCE_RESTRAINTS 1 {len(groups)}"]
    for group in groups:
        lines.append(
            f"{group['lower']:.9g} {group['upper']:.9g} {group['weight']:.9g} {len(group['pairs'])}"
        )
        lines.extend(f"{i} {j}" for i, j in group["pairs"])
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".json").write_text(json.dumps(groups, indent=2) + "\n")
    return path
