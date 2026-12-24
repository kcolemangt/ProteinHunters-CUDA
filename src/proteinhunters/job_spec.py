"Build a structure-prediction job from target flags, as an alternative to a prepared job file."

import copy
import string

from proteinhunters.nucleic_redesign import reverse_complement

BINDER_ID = "A"
PARTNER_ID = "B"
NUCLEIC_KINDS = ("dna", "rna")
PROTEIN_LETTERS = set("ACDEFGHIKLMNPQRSTVWYX")
NUCLEIC_LETTERS = {"dna": set("ACGTN"), "rna": set("ACGUN")}


def binder_strands(job):
    "The binder's entities: chain A, and chain B as well when the binder is a duplex."
    entities = job["sequences"]
    strands = [entities[0][next(iter(entities[0]))]]
    if (
        next(iter(entities[0])) == "dna"
        and len(entities) > 1
        and next(iter(entities[1])) == "dna"
        and entities[1]["dna"].get("id") == "B"
    ):
        strands.append(entities[1]["dna"])
    return strands


def binder_only_job(job):
    """Copy a prediction job with only binder entities and their internal bonds."""
    apo = copy.deepcopy(job)
    strands = binder_strands(apo)
    apo["sequences"] = apo["sequences"][: len(strands)]
    if "bondedAtomPairs" in apo:
        chains = set()
        for strand in strands:
            ids = strand["id"]
            chains.update([ids] if isinstance(ids, str) else ids)
        apo["bondedAtomPairs"] = [
            bond
            for bond in apo["bondedAtomPairs"]
            if all(end[0] in chains for end in bond)
        ]
    return apo


def chain_ids(count, start=1):
    """Chain letters after the binder: B, C, ... then AA, AB, ... past Z."""
    letters = string.ascii_uppercase
    ids = []
    for index in range(start, start + count):
        name = ""
        while True:
            name = letters[index % 26] + name
            index = index // 26 - 1
            if index < 0:
                break
        ids.append(name)
    return ids


def clean_sequence(sequence, kind, where):
    text = "".join(sequence.split()).upper()
    if not text:
        raise ValueError(f"{where} is empty")
    allowed = NUCLEIC_LETTERS[kind] if kind in NUCLEIC_KINDS else PROTEIN_LETTERS
    unknown = sorted(set(text) - allowed)
    if unknown:
        raise ValueError(
            f"{where} has characters that are not {kind}: {''.join(unknown)}"
        )
    return text


def build(
    *,
    binder_length=None,
    binder_sequence=None,
    targets=(),
    nucleic=(),
    ligand_smiles=(),
    ligand_ccd=(),
    name="design",
    seed=1,
    binder_kind="protein",
):
    """Return a structure-prediction job document: binder A, then every target entity in order.

    `targets` are protein chains (a ':'-separated string counts as several), `nucleic`
    is a sequence of (kind, sequence) pairs, and the ligands are SMILES strings or CCD
    codes. Exactly one of `binder_length` or `binder_sequence` sets the binder.
    """
    if (binder_length is None) == (binder_sequence is None):
        raise ValueError("Give exactly one of binder_length or binder_sequence")
    if binder_kind not in ("protein",) + NUCLEIC_KINDS:
        raise ValueError(
            f"binder_kind must be protein, dna or rna, not {binder_kind!r}"
        )
    if binder_sequence is None:
        if not isinstance(binder_length, int) or binder_length < 1:
            raise ValueError("binder_length must be a positive integer")

        binder = ("N" if binder_kind in NUCLEIC_KINDS else "X") * binder_length
    else:
        binder = clean_sequence(binder_sequence, binder_kind, "binder_sequence")
    chains = []
    for index, target in enumerate(targets):
        for part in str(target).split(":"):
            chains.append(
                ("protein", clean_sequence(part, "protein", f"target {index + 1}"))
            )
    for index, (kind, sequence) in enumerate(nucleic):
        if kind not in NUCLEIC_KINDS:
            raise ValueError(f"nucleic kind must be dna or rna, not {kind!r}")
        chains.append(
            (kind, clean_sequence(sequence, kind, f"{kind} target {index + 1}"))
        )
    ligands = [("smiles", s) for s in ligand_smiles] + [("ccd", c) for c in ligand_ccd]
    if not chains and not ligands:
        raise ValueError("A design needs at least one target entity")

    if binder_kind == "protein":
        sequences = [
            {
                "protein": {
                    "id": BINDER_ID,
                    "sequence": binder,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
    elif binder_kind == "dna":
        sequences = [
            {"dna": {"id": BINDER_ID, "sequence": binder}},
            {"dna": {"id": PARTNER_ID, "sequence": reverse_complement(binder)}},
        ]
    else:
        sequences = [{binder_kind: {"id": BINDER_ID, "sequence": binder}}]
    ids = chain_ids(len(chains) + len(ligands), start=len(sequences))
    for (kind, sequence), chain in zip(chains, ids):
        if kind == "protein":
            sequences.append(
                {
                    "protein": {
                        "id": chain,
                        "sequence": sequence,
                        "unpairedMsa": "",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            )
        else:
            sequences.append({kind: {"id": chain, "sequence": sequence}})
    for (kind, value), chain in zip(ligands, ids[len(chains) :]):
        key = "smiles" if kind == "smiles" else "ccdCodes"
        sequences.append(
            {"ligand": {"id": chain, key: value if kind == "smiles" else [value]}}
        )
    return {
        "name": name,
        "modelSeeds": [seed],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }
