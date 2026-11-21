"Scalar design scores, on the definitions the binder-design literature filters on."

import math

import numpy as np

IPAE_NORMALIZER = 31.0
INTERFACE_CONTACT_ANGSTROM = 4.0
CLASH_ANGSTROM = 2.5
CHAIN_BREAK_ANGSTROM = 4.3
HYDROPHOBIC = frozenset("ACVILMFWY")
RELATIVE_SASA_EXPOSED = 0.2

MAX_RESIDUE_SASA = {
    "A": 121.0,
    "R": 265.0,
    "N": 187.0,
    "D": 187.0,
    "C": 148.0,
    "Q": 214.0,
    "E": 214.0,
    "G": 97.0,
    "H": 216.0,
    "I": 195.0,
    "L": 191.0,
    "K": 230.0,
    "M": 203.0,
    "F": 228.0,
    "P": 154.0,
    "S": 143.0,
    "T": 163.0,
    "W": 264.0,
    "Y": 255.0,
    "V": 165.0,
}


def _finite(values):
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def pae_scores(pae, chain_ids, binder_chain="A"):
    """Interface PAE, in angstroms and on BindCraft2's normalized scale.

    The interface is BOTH off-diagonal blocks - binder->target and target->binder - since
    PAE is not symmetric and a mean over one block alone is a different statistic.
    """
    out = {
        "i_pae_mean": math.nan,
        "i_pae_min": math.nan,
        "i_pae_median": math.nan,
        "i_pae_norm": math.nan,
        "pae_interaction": math.nan,
        "pae_mean": math.nan,
    }
    pae = np.asarray(pae, dtype=float)
    if pae.ndim != 2:
        return out
    ids = np.asarray(chain_ids)
    n = min(len(ids), pae.shape[0], pae.shape[1])
    ids, pae = ids[:n], pae[:n, :n]
    whole = _finite(pae)
    if whole.size:
        out["pae_mean"] = float(whole.mean())
    binder = ids == binder_chain
    if not binder.any() or binder.all():
        return out
    target = ~binder
    across = _finite(
        np.concatenate(
            [pae[np.ix_(binder, target)].ravel(), pae[np.ix_(target, binder)].ravel()]
        )
    )
    if not across.size:
        return out
    out["i_pae_mean"] = float(across.mean())
    out["i_pae_min"] = float(across.min())
    out["i_pae_median"] = float(np.median(across))
    out["i_pae_norm"] = out["i_pae_mean"] / IPAE_NORMALIZER

    out["pae_interaction"] = out["i_pae_mean"]
    return out


def per_target_pae(pae, chain_ids, binder_chain="A"):
    """Interface PAE against EACH target chain separately.

    `pae_scores` above splits the matrix as binder against everything-else, which is the
    right statistic for a single target and the wrong one for two. A binder that grips
    chain B and ignores chain C scores well there, and nothing in the record would show
    it - the bispecific case cannot even be RECOGNISED without this split.

    Returns {chain_id: {...}} for every non-binder chain, each with the same scalars
    `pae_scores` reports, so the two can be read side by side. An empty mapping means the
    matrix or the chain ids were unusable, never that the interfaces were perfect.
    """
    out = {}
    pae = np.asarray(pae, dtype=float)
    if pae.ndim != 2:
        return out
    ids = np.asarray(chain_ids)
    n = min(len(ids), pae.shape[0], pae.shape[1])
    ids, pae = ids[:n], pae[:n, :n]
    binder = ids == binder_chain
    if not binder.any() or binder.all():
        return out
    for chain in [c for c in dict.fromkeys(ids.tolist()) if c != binder_chain]:
        target = ids == chain
        across = _finite(
            np.concatenate(
                [
                    pae[np.ix_(binder, target)].ravel(),
                    pae[np.ix_(target, binder)].ravel(),
                ]
            )
        )
        if not across.size:
            continue
        mean = float(across.mean())
        out[str(chain)] = {
            "i_pae_mean": mean,
            "i_pae_min": float(across.min()),
            "i_pae_median": float(np.median(across)),
            "i_pae_norm": mean / IPAE_NORMALIZER,
            "pae_interaction": mean,
            "target_residues": int(target.sum()),
        }
    return out


def chain_pair_scores(summary, binder_chain="A"):
    """Per-target ipTM and minimum interface PAE from a model_summary_confidences blob.

    This is the retrospective route. `per_target_pae` above needs the full NxN PAE
    matrix, which is discarded right after a fold, so it only works live. The SUMMARY
    survives, and it already carries `chain_pair_iptm` and `chain_pair_pae_min` - square
    matrices over the distinct chains - so every finished campaign can still be split per
    target without refolding anything.

    `chain_pair_pae_min` is a MINIMUM, not the mean `pae_scores` reports. The two are not
    interchangeable and are named differently here so they cannot be confused.
    """
    out = {}
    ids = summary.get("chain_ids") or []

    order = list(dict.fromkeys(ids))
    if binder_chain not in order:
        return out
    b = order.index(binder_chain)
    iptm = summary.get("chain_pair_iptm") or []
    pae = summary.get("chain_pair_pae_min") or []
    for i, chain in enumerate(order):
        if chain == binder_chain:
            continue
        entry = {}
        try:
            entry["iptm"] = float(iptm[b][i])
        except Exception:
            pass
        try:
            entry["pae_min"] = float(max(pae[b][i], pae[i][b]))
        except Exception:
            pass
        if entry:
            out[str(chain)] = entry
    return out


def weakest_target(per_target):
    """The target the binder engages WORST, by interface PAE - the bispecific bottleneck.

    A dual-target design is only as good as its weaker interface, so the max of the
    per-target means is the number to gate on, not the pooled mean which a single strong
    interface can carry.
    """
    if not per_target:
        return None, math.nan
    chain = max(per_target, key=lambda c: per_target[c]["i_pae_mean"])
    return chain, per_target[chain]["i_pae_mean"]


def plddt_scores(atom_plddts, atom_chain_ids, binder_chain="A"):
    """Mean pLDDT overall, for the binder, and for the target, on the native 0-100 scale."""
    out = {"plddt": math.nan, "binder_plddt": math.nan, "target_plddt": math.nan}
    scores = np.asarray(atom_plddts, dtype=float)
    ids = np.asarray(atom_chain_ids)
    n = min(len(scores), len(ids))
    scores, ids = scores[:n], ids[:n]
    if not n:
        return out
    whole = _finite(scores)
    if whole.size:
        out["plddt"] = float(whole.mean())
    for key, mask in (
        ("binder_plddt", ids == binder_chain),
        ("target_plddt", ids != binder_chain),
    ):
        sub = _finite(scores[mask])
        if sub.size:
            out[key] = float(sub.mean())
    return out


def _chains(path):
    import gemmi

    structure = gemmi.read_structure(str(path))
    structure.setup_entities()
    return structure[0]


def structure_scores(path, binder_chain="A"):
    """Interface size, clashes and backbone continuity, read from the published fold.

    Definitions follow BindCraft2's: an interface residue has any atom within 4 A of the
    other side, a clash is an INTERCHAIN atom pair within 2.5 A (intrachain contacts are
    not clashes here), and a chain break is consecutive CA atoms more than 4.3 A apart.
    """
    out = {
        "interface_residues": None,
        "backbone_clashes": None,
        "all_atom_clashes": None,
        "binder_chain_breaks": None,
        "binder_length": None,
    }
    try:
        model = _chains(path)
    except Exception:
        return out
    binder, target = [], []
    for chain in model:
        (binder if chain.name == binder_chain else target).append(chain)
    if not binder or not target:
        return out

    def atoms(chains, name=None):
        return [
            (a.pos.x, a.pos.y, a.pos.z)
            for c in chains
            for r in c
            for a in r
            if name is None or a.name == name
        ]

    b_all, t_all = np.asarray(atoms(binder)), np.asarray(atoms(target))
    b_ca, t_ca = np.asarray(atoms(binder, "CA")), np.asarray(atoms(target, "CA"))
    if not len(b_all) or not len(t_all):
        return out

    def pair_counts(x, y, cutoff):
        if not len(x) or not len(y):
            return 0
        d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
        return int((d < cutoff).sum())

    out["all_atom_clashes"] = pair_counts(b_all, t_all, CLASH_ANGSTROM)
    out["backbone_clashes"] = pair_counts(b_ca, t_ca, CLASH_ANGSTROM)

    contacted = 0
    for chain in binder:
        for residue in chain:
            coords = np.asarray([(a.pos.x, a.pos.y, a.pos.z) for a in residue])
            if not len(coords):
                continue
            d = np.linalg.norm(coords[:, None, :] - t_all[None, :, :], axis=-1)
            contacted += int((d < INTERFACE_CONTACT_ANGSTROM).any())
    out["interface_residues"] = contacted

    breaks = 0
    length = 0
    for chain in binder:
        ca = np.asarray(
            [(a.pos.x, a.pos.y, a.pos.z) for r in chain for a in r if a.name == "CA"]
        )
        length += len(ca)
        if len(ca) > 1:
            step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
            breaks += int((step > CHAIN_BREAK_ANGSTROM).sum())
    out["binder_chain_breaks"] = breaks
    out["binder_length"] = length
    return out


def sequence_scores(sequence):
    """Composition terms that need no structure: charge, pI proxy, hydrophobic fraction."""
    out = {
        "binder_net_charge": None,
        "binder_hydrophobic_fraction": None,
        "binder_cysteines": None,
    }
    if not sequence:
        return out
    seq = sequence.upper()
    out["binder_net_charge"] = (
        seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")
    )
    out["binder_hydrophobic_fraction"] = sum(c in HYDROPHOBIC for c in seq) / len(seq)
    out["binder_cysteines"] = seq.count("C")
    return out


def surface_hydrophobicity(path, sequence=None, binder_chain="A"):
    """Fraction of the FREE binder's exposed residues that are hydrophobic.

    Exposure is relative SASA >= 0.2 against Tien's maxima, as BindCraft2 defines it.
    Returns NaN when biotite is unavailable rather than guessing.
    """
    try:
        import biotite.structure as struc
        import biotite.structure.io.pdbx as pdbx
    except ImportError:
        return math.nan
    try:
        f = pdbx.CIFFile.read(str(path))
        array = pdbx.get_structure(f, model=1)
        array = array[array.chain_id == binder_chain]
        if not array.array_length():
            return math.nan
        sasa = struc.sasa(array, point_number=100)
        per_res = struc.apply_residue_wise(array, sasa, np.nansum)
        names = struc.get_residue_starts(array)
        codes = [struc.info.one_letter_code(array.res_name[i]) or "X" for i in names]
        exposed_hydrophobic = exposed = 0
        for code, area in zip(codes, per_res):
            cap = MAX_RESIDUE_SASA.get(code)
            if not cap or not np.isfinite(area):
                continue
            if area / cap >= RELATIVE_SASA_EXPOSED:
                exposed += 1
                exposed_hydrophobic += code in HYDROPHOBIC
        return float(exposed_hydrophobic / exposed) if exposed else math.nan
    except Exception:
        return math.nan


def secondary_structure(path, binder_chain="A"):
    """Helix / sheet / loop fractions over the binder, by DSSP."""
    out = {
        "binder_helix_fraction": math.nan,
        "binder_sheet_fraction": math.nan,
        "binder_loop_fraction": math.nan,
    }
    try:
        import pydssp
    except ImportError:
        return out
    try:
        model = _chains(path)
        coords = []
        for chain in model:
            if chain.name != binder_chain:
                continue
            for residue in chain:
                backbone = {a.name: a for a in residue}
                if not {"N", "CA", "C", "O"} <= backbone.keys():
                    continue
                coords.append(
                    [
                        [backbone[n].pos.x, backbone[n].pos.y, backbone[n].pos.z]
                        for n in ("N", "CA", "C", "O")
                    ]
                )
        if len(coords) < 4:
            return out
        codes = pydssp.assign(np.asarray(coords, dtype=float), out_type="c3")
        total = len(codes)
        out["binder_helix_fraction"] = sum(c == "H" for c in codes) / total
        out["binder_sheet_fraction"] = sum(c == "E" for c in codes) / total
        out["binder_loop_fraction"] = sum(c == "-" for c in codes) / total
    except Exception:
        return out
    return out


METRIC_ALIASES = {
    "plddt": "complex_plddt",
    "apo_plddt": "apo_binder_plddt",
    "apo_rmsd": "binder_apo_holo_rmsd_angstrom",
}


def success_criteria(metrics):
    "Each paper's in-silico success test, evaluated independently."

    def get(key):
        v = metrics.get(key)
        if v is None:
            v = metrics.get(METRIC_ALIASES.get(key, key))
        if v is None:
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def verdict(*tests):
        if any(value is None for value, _ in tests):
            return None
        return all(check(value) for value, check in tests)

    plddt = get("binder_plddt")

    apo = get("apo_plddt")
    apo_unit = None if apo is None else (apo / 100.0 if apo > 1.5 else apo)
    complex_plddt = get("plddt")
    complex_unit = (
        None
        if complex_plddt is None
        else (complex_plddt / 100.0 if complex_plddt > 1.5 else complex_plddt)
    )

    out = {}
    out["success_rfdiffusion"] = verdict(
        (get("pae_interaction"), lambda v: v < 10.0),
        (plddt, lambda v: (v if v > 1.5 else v * 100) > 80.0),
        (get("apo_rmsd"), lambda v: v < 1.0),
    )
    out["success_alphaproteo"] = verdict(
        (get("i_pae_mean"), lambda v: v < 7.0),
        (complex_unit, lambda v: v > 0.90),
        (get("apo_rmsd"), lambda v: v < 1.5),
    )
    out["success_bindcraft2"] = verdict(
        (get("iptm"), lambda v: v >= 0.70),
        (get("ptm"), lambda v: v >= 0.55),
        (get("i_pae_norm"), lambda v: v <= 0.35),
        (apo_unit, lambda v: v >= 0.70),
        (get("backbone_clashes"), lambda v: v == 0),
        (get("interface_residues"), lambda v: v >= 7),
    )
    out["success_iptm80"] = verdict((get("iptm"), lambda v: v >= 0.80))
    return out
