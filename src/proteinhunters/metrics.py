"Structure confidence and geometry metrics."

import math
from pathlib import Path

import gemmi
import numpy as np

MAX_BINDER_RG_ANGSTROM = 20.0
PREFERRED_BINDER_RG_ANGSTROM = 18.5


def _ipsae_scorer():
    return ipSAE


def _binder_ca(path, chain):
    structure = gemmi.read_structure(str(path))
    if not len(structure) or chain not in [c.name for c in structure[0]]:
        raise ValueError(f"Missing binder chain {chain}")
    coordinates, sequence = [], []
    for residue in structure[0][chain]:
        info = gemmi.find_tabulated_residue(residue.name)
        letter = info.one_letter_code.upper()
        if len(letter) != 1 or letter not in "ACDEFGHIKLMNPQRSTVWY":
            if any(a.name == "CA" for a in residue):
                raise ValueError(f"Unknown binder residue {residue.name}")
            continue
        atoms = [a for a in residue if a.name == "CA"]
        if len(atoms) != 1:
            raise ValueError("Apo/holo comparison requires one CA per binder residue")
        coordinates.append([atoms[0].pos.x, atoms[0].pos.y, atoms[0].pos.z])
        sequence.append(letter)
    xyz = np.asarray(coordinates, dtype=float)
    if len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError("At least three finite binder CA positions are required")
    return xyz, "".join(sequence)


def binder_apo_holo_rmsd(holo, apo, *, binder_chain="A", apo_chain="A"):
    """CA RMSD in Å after a proper rigid Kabsch fit; sequences must match exactly."""
    x, sequence = _binder_ca(holo, binder_chain)
    y, apo_sequence = _binder_ca(apo, apo_chain)
    if sequence != apo_sequence or x.shape != y.shape:
        raise ValueError("Apo and holo binder sequences or CA counts differ")
    x, y = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    sign = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return float(np.sqrt(np.mean(np.sum((x @ rotation - y) ** 2, axis=1))))


def design_metric_record(
    metrics,
    *,
    holo=None,
    apo=None,
    apo_metrics=None,
    binder_chain="A",
    stage_seconds=None,
    memory=None,
    validation=None,
    plddt_scale=1,
):
    """Normalize existing scores and expose missing measurements instead of inventing them.

    pLDDT is exported on [0,1]; supply plddt_scale=100 for [0,100] input scores.
    `memory` retains its measurement method and scope, including sampled bounds.
    ipSAE is supplied by the existing scorer, not recomputed with a new formula.
    """
    if plddt_scale not in (1, 100):
        raise ValueError("plddt_scale must be 1 or 100")
    missing = {}

    def number(name, value, *, divisor=1, maximum=None):
        try:
            result = float(value) / divisor
            if (
                not math.isfinite(result)
                or result < 0
                or (maximum is not None and result > maximum)
            ):
                raise ValueError
            return result
        except (TypeError, ValueError, OverflowError):
            missing[name] = "not_recorded" if value is None else "invalid_or_nonfinite"
            return None

    record = {
        name: number(name, metrics.get(source), divisor=divisor, maximum=1)
        for name, source, divisor in [
            ("binder_plddt", "binder_plddt", plddt_scale),
            ("complex_plddt", "plddt", plddt_scale),
            ("iptm", "iptm", 1),
            ("ptm", "ptm", 1),
            ("ipsae", "ipsae", 1),
            ("ipsae_max", "ipsae_max", 1),
            ("ipsae_mean", "ipsae_mean", 1),
        ]
    }
    record["apo_binder_plddt"] = number(
        "apo_binder_plddt",
        (apo_metrics or {}).get("plddt"),
        divisor=plddt_scale,
        maximum=1,
    )

    for name in (
        "i_pae_mean",
        "i_pae_min",
        "i_pae_median",
        "pae_interaction",
        "pae_mean",
    ):
        if name in metrics:
            record[name] = number(name, metrics.get(name))
    for name in (
        "i_pae_norm",
        "target_plddt",
        "binder_helix_fraction",
        "binder_sheet_fraction",
        "binder_loop_fraction",
    ):
        if name in metrics:
            record[name] = number(name, metrics.get(name))
    for name in (
        "interface_residues",
        "backbone_clashes",
        "all_atom_clashes",
        "binder_chain_breaks",
        "binder_length",
    ):
        if name in metrics and metrics[name] is not None:
            record[name] = metrics[name]
    record["binder_apo_holo_rmsd_angstrom"] = None
    if holo is not None and apo is not None:
        try:
            record["binder_apo_holo_rmsd_angstrom"] = binder_apo_holo_rmsd(
                holo, apo, binder_chain=binder_chain
            )
        except (ValueError, OSError, RuntimeError) as error:
            missing["binder_apo_holo_rmsd_angstrom"] = str(error)
    else:
        missing["binder_apo_holo_rmsd_angstrom"] = "apo_or_holo_structure_not_recorded"
    record["stage_seconds"] = {
        name: number(name + "_seconds", (stage_seconds or {}).get(name))
        for name in (
            "setup",
            "generation",
            "prediction",
            "redesign",
            "validation",
            "apo",
        )
    }
    memory = dict(memory or {})
    memory["observed_peak_mib"] = number(
        "observed_peak_mib", memory.get("observed_peak_mib")
    )
    memory.setdefault("method", "not_recorded")
    record.update(
        memory=memory,
        validation=validation or {},
        missing=missing,
        holo_structure=str(Path(holo)) if holo is not None else None,
        apo_structure=str(Path(apo)) if apo is not None else None,
        protocol=dict(
            plddt_scale="0_to_1",
            apo_holo_atoms="binder_CA",
            plddt_aggregation="mean_prediction_atom_confidence",
            apo_holo_alignment="proper_rotation_Kabsch",
            rmsd_units="angstrom",
        ),
    )
    return record


def interface_pae_scores(
    pae: np.ndarray, chain_ids, binder_chain: str
) -> dict[str, float]:
    "ipSAE for the binder against each partner chain, best pair reported."
    out = {"ipsae": float("nan"), "ipsae_max": float("nan"), "ipsae_mean": float("nan")}
    try:
        ipSAE = _ipsae_scorer()
    except ImportError:
        return out

    ids = np.asarray(chain_ids)
    uniq = list(dict.fromkeys(ids.tolist()))
    if len(uniq) < 2 or binder_chain not in uniq:
        return out

    order = [binder_chain] + [c for c in uniq if c != binder_chain]
    asym = np.array([order.index(c) for c in ids], dtype=int)

    n = min(len(asym), pae.shape[-1])
    try:
        i_min, i_max, i_mean = ipSAE(num_tokens=n, asym_ids=asym, full_pae=pae)
    except Exception:
        return out
    k = len(set(asym[:n].tolist()))
    if k < 2:
        return out
    out["ipsae"] = float(np.max([i_min[0, 0, j] for j in range(1, k)]))
    out["ipsae_max"] = float(np.max([i_max[0, 0, j] for j in range(1, k)]))
    out["ipsae_mean"] = float(np.max([i_mean[0, 0, j] for j in range(1, k)]))
    return out


def interface_pae_stats(
    pae: np.ndarray, chain_ids, binder_chain: str
) -> dict[str, float]:
    "Raw interface PAE between the binder and its partners, in angstroms."
    out = {
        "i_pae_mean": float("nan"),
        "i_pae_min": float("nan"),
        "i_pae_median": float("nan"),
        "pae_interaction": float("nan"),
    }
    pae = np.asarray(pae, dtype=float)
    if pae.ndim != 2:
        return out
    ids = np.asarray(chain_ids)
    n = min(len(ids), pae.shape[0], pae.shape[1])
    ids, pae = ids[:n], pae[:n, :n]
    binder = ids == binder_chain
    target = ~binder
    if not binder.any() or not target.any():
        return out
    both = np.concatenate(
        [pae[np.ix_(binder, target)].ravel(), pae[np.ix_(target, binder)].ravel()]
    )
    both = both[np.isfinite(both)]
    if not both.size:
        return out
    out["i_pae_mean"] = float(both.mean())
    out["i_pae_min"] = float(both.min())
    out["i_pae_median"] = float(np.median(both))
    out["pae_interaction"] = out["i_pae_mean"]
    return out


def predicted_plddt(path, binder_chain="A"):
    """Read atom pLDDT from a known prediction CIF, never an experimental template."""
    structure = gemmi.read_structure(str(path))
    all_scores, binder_scores = [], []
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                score = float(atom.b_iso) / 100
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Prediction CIF has invalid atom pLDDT")
                all_scores.append(score)
                if chain.name == binder_chain:
                    binder_scores.append(score)
    if not all_scores or not binder_scores:
        raise ValueError("Prediction CIF has no scored binder atoms")
    return dict(
        plddt=float(np.mean(all_scores)), binder_plddt=float(np.mean(binder_scores))
    )


def native_plddt(path, confidence, binder_chain="A"):
    """Score unrounded native confidence, verifying its atom order against CIF."""
    structure = gemmi.read_structure(str(path))
    chains = [
        chain.name for chain in structure[0] for residue in chain for atom in residue
    ]
    if chains != confidence["atom_chain_ids"]:
        raise ValueError("Confidence atom chains do not match prediction CIF")
    scores = np.asarray(confidence["atom_plddts"], dtype=np.float64)
    if (
        scores.shape != (len(chains),)
        or not len(scores)
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(scores > 100)
    ):
        raise ValueError("Invalid native atom pLDDT")
    binder = np.asarray(chains) == binder_chain
    if not binder.any():
        raise ValueError("Prediction has no scored binder atoms")
    return dict(
        plddt=float(np.mean(scores / 100)),
        binder_plddt=float(np.mean(scores[binder] / 100)),
    )


def radius_of_gyration(coords):
    x = np.asarray(coords, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("At least two finite binder CA coordinates are required")
    return float(np.sqrt(np.mean(np.sum((x - x.mean(axis=0)) ** 2, axis=1))))


def rg_decision(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    return dict(
        rg_angstrom=v,
        passed=math.isfinite(v) and v <= MAX_BINDER_RG_ANGSTROM,
        preferred=math.isfinite(v) and v < PREFERRED_BINDER_RG_ANGSTROM,
        max_angstrom=MAX_BINDER_RG_ANGSTROM,
        preferred_below_angstrom=PREFERRED_BINDER_RG_ANGSTROM,
    )


def choose_compact_candidate(
    candidates, metric_key, quality_threshold, require_rg=True
):
    "Pick a cycle's winner. With require_rg off, radius of gyration is not consulted."
    if not require_rg:
        preferred = [c for c in candidates if c[metric_key] > quality_threshold]
        return (
            max(preferred or candidates, key=lambda c: c[metric_key])
            if candidates
            else None
        )
    eligible = [c for c in candidates if rg_decision(c.get("binder_rg"))["passed"]]
    if not eligible:
        return None
    preferred = [
        c
        for c in eligible
        if c[metric_key] > quality_threshold
        and rg_decision(c["binder_rg"])["preferred"]
    ]
    return max(preferred or eligible, key=lambda c: c[metric_key])


def binder_rg(path, sequence=None, chain="A"):
    import gemmi

    st = gemmi.read_structure(str(path))
    coords = []
    actual = []
    nucleic = False
    for residue in st[0][chain]:
        tab = gemmi.find_tabulated_residue(residue.name)

        trace = "C1'" if tab.is_nucleic_acid() else "CA"
        nucleic = nucleic or tab.is_nucleic_acid()
        atoms = [a for a in residue if a.name == trace]
        if not atoms:
            continue
        if len(atoms) != 1:
            raise ValueError(f"Ambiguous {trace} conformers")
        a = atoms[0]
        coords.append([a.pos.x, a.pos.y, a.pos.z])
        actual.append(tab.one_letter_code)
    if sequence is not None and "".join(actual) != sequence:
        raise ValueError("Binder chain/sequence mismatch")
    decision = rg_decision(radius_of_gyration(coords))
    if nucleic:
        decision.update(
            passed=None,
            preferred=None,
            max_angstrom=None,
            preferred_below_angstrom=None,
        )
    return decision


def ipSAE(*, num_tokens, asym_ids, full_pae, pae_cutoff: float = 10):
    """Interface predicted Structural Alignment Error (min/max/mean matrices)."""
    if full_pae.ndim == 2:
        full_pae = full_pae[np.newaxis, ...]
    full_pae = full_pae[:, :num_tokens, :num_tokens]
    asym_ids = asym_ids[:num_tokens]
    uniq = np.unique(asym_ids)
    nC, nS = len(uniq), full_pae.shape[0]
    ipsae = np.zeros((nS, nC, nC))

    def d0(L):
        return (1.24 * np.cbrt(L - 15) - 1.8).clip(min=1)

    for i, a1 in enumerate(uniq):
        sub = full_pae[:, asym_ids == a1, :]
        for j, a2 in enumerate(uniq):
            ss = sub[:, :, asym_ids == a2]
            m = ss < pae_cutoff
            L = (np.sum(m, -1) > 0).sum(1) + (np.sum(m, -2) > 0).sum(1)
            tmp = 1.0 / (1.0 + (ss / d0(L)[:, None, None]) ** 2)
            numer = (tmp * m).sum(-1)
            counts = m.sum(-1)
            res = np.divide(
                numer, counts, out=np.zeros_like(numer, float), where=counts > 0
            )
            ipsae[:, i, j] = np.max(res, axis=-1)

    ipsae_min = np.minimum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_max = np.maximum(ipsae, np.transpose(ipsae, (0, 2, 1)))
    ipsae_mean = 0.5 * (ipsae + np.transpose(ipsae, (0, 2, 1)))
    return ipsae_min, ipsae_max, ipsae_mean
