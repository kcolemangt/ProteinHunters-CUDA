"""Configurable design acceptance presets and small-molecule buried SASA metrics.

Keeps ``panel-v1`` as the default ProteinHunters-CUDA gate while letting users
evaluate or filter any campaign against standard thresholds from other binder
design papers (BindCraft, Protein-Hunter, RFdiffusion strict, Ligand pocket).

Can also be invoked directly to compare a finished run across all presets:
    python -m proteinhunters.success_rate runs/my-campaign
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Bondi van der Waals radii (Angstroms) for Shrake-Rupley SASA
_VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SE": 1.90,
}
_WATER_PROBE = 1.4


@dataclass(frozen=True)
class SuccessPreset:
    """Named acceptance-threshold preset from ProteinHunters-CUDA or literature."""

    name: str
    reference: str
    min_iptm: float | None = None
    min_plddt: float | None = None
    min_apo_plddt: float | None = None
    max_apo_rmsd: float | None = None
    max_rg: float | None = None
    max_alanine_fraction: float | None = None
    min_ipsae: float | None = None
    min_ligand_buried_fraction: float | None = None
    max_cyclic_nc_angstrom: float | None = None
    min_cdr_contact_fraction: float | None = None


SUCCESS_PRESETS: dict[str, SuccessPreset] = {
    "panel-v1": SuccessPreset(
        name="panel-v1",
        reference="ProteinHunters-CUDA default (OpenDDE cross-validated)",
        min_iptm=0.70,
        min_apo_plddt=0.70,
        max_apo_rmsd=3.5,
        max_rg=18.5,
    ),
    "protein-hunter": SuccessPreset(
        name="protein-hunter",
        reference="Protein-Hunter (Cho et al., 2025)",
        min_iptm=0.70,
        min_plddt=0.80,
        max_apo_rmsd=2.5,
        max_alanine_fraction=0.20,
    ),
    "bindcraft": SuccessPreset(
        name="bindcraft",
        reference="BindCraft (Pacesa et al., Nature 2025)",
        min_iptm=0.50,
        min_plddt=0.80,
        max_apo_rmsd=3.5,
    ),
    "rfdiffusion-strict": SuccessPreset(
        name="rfdiffusion-strict",
        reference="RFdiffusion / Baker Lab strict self-consistency",
        min_iptm=0.80,
        min_plddt=0.85,
        min_apo_plddt=0.85,
        max_apo_rmsd=2.0,
    ),
    "ipsae-protein": SuccessPreset(
        name="ipsae-protein",
        reference="ipSAE interface gate (Dunbrack Lab / protein targets)",
        min_iptm=0.70,
        min_ipsae=0.60,
        min_apo_plddt=0.70,
        max_apo_rmsd=3.5,
    ),
    "ligand-pocket": SuccessPreset(
        name="ligand-pocket",
        reference="RFdiffusionAA / LigandMPNN deep small-molecule pocket",
        min_iptm=0.70,
        min_plddt=0.80,
        max_apo_rmsd=2.5,
        min_ligand_buried_fraction=0.80,
    ),
    "antibody-cdr": SuccessPreset(
        name="antibody-cdr",
        reference="Antibody CDR-mediated binding (majority of contacts on CDRs)",
        min_iptm=0.70,
        min_plddt=0.80,
        min_cdr_contact_fraction=0.50,
    ),
}


def get_preset(name: str) -> SuccessPreset:
    """Return a named ``SuccessPreset``, raising ``KeyError`` with valid options."""
    key = name.strip().lower()
    if key in ("tuned", "default"):
        key = "panel-v1"
    if key not in SUCCESS_PRESETS:
        valid = ", ".join(sorted(SUCCESS_PRESETS))
        raise KeyError(f"Unknown success preset {name!r}; expected one of: {valid}")
    return SUCCESS_PRESETS[key]


def _fibonacci_sphere(n_points: int = 92) -> np.ndarray:
    phi = math.pi * (3.0 - math.sqrt(5.0))
    pts = []
    for i in range(n_points):
        y = 1.0 - (i / float(n_points - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        pts.append((math.cos(theta) * r, y, math.sin(theta) * r))
    return np.asarray(pts, dtype=np.float64)


_UNIT_SPHERE = _fibonacci_sphere(92)


def measure_ligand_buriedness(cif_path: Path | str) -> dict[str, float] | None:
    """Compute Shrake-Rupley ligand buried SASA fraction, delta-SASA (A^2), and <4.5 A contacts.

    Returns ``None`` if the mmCIF contains no non-hydrogen ``HETATM`` ligand atoms
    or no polymer ``ATOM`` records.
    """
    path = Path(cif_path)
    cols: list[str] = []
    in_atom = False
    p_xyz: list[tuple[float, float, float]] = []
    p_rad: list[float] = []
    l_xyz: list[tuple[float, float, float]] = []
    l_rad: list[float] = []

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            cols.append(s)
            in_atom = True
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            row = dict(zip(cols, toks))
            el = (row.get("_atom_site.type_symbol") or "C").upper()
            if el == "H":
                continue
            xyz = (
                float(row["_atom_site.Cartn_x"]),
                float(row["_atom_site.Cartn_y"]),
                float(row["_atom_site.Cartn_z"]),
            )
            rad = _VDW_RADII.get(el, 1.70) + _WATER_PROBE
            if row.get("_atom_site.group_PDB", toks[0]) == "HETATM":
                l_xyz.append(xyz)
                l_rad.append(rad)
            else:
                p_xyz.append(xyz)
                p_rad.append(rad)
        elif (
            in_atom
            and (s.startswith("#") or s.startswith("loop_"))
            and (p_xyz or l_xyz)
        ):
            break

    if not l_xyz or not p_xyz:
        return None

    p_arr = np.asarray(p_xyz, dtype=np.float64)
    p_r = np.asarray(p_rad, dtype=np.float64)
    l_arr = np.asarray(l_xyz, dtype=np.float64)
    l_r = np.asarray(l_rad, dtype=np.float64)

    def _sasa(occ_xyz: np.ndarray, occ_r: np.ndarray) -> float:
        total = 0.0
        for i in range(len(l_arr)):
            pts = l_arr[i] + l_r[i] * _UNIT_SPHERE
            d2 = np.sum((pts[:, None, :] - occ_xyz[None, :, :]) ** 2, axis=2)
            mask = d2 < (occ_r[None, :] ** 2)
            mask[:, i] = False
            exposed = int(np.sum(~np.any(mask, axis=1)))
            total += (exposed / len(_UNIT_SPHERE)) * 4.0 * math.pi * (l_r[i] ** 2)
        return total

    sasa_apo = _sasa(l_arr, l_r)
    sasa_holo = _sasa(np.vstack([l_arr, p_arr]), np.concatenate([l_r, p_r]))
    buried_frac = max(0.0, min(1.0, 1.0 - sasa_holo / max(sasa_apo, 1e-6)))
    d2_lp = np.sum((l_arr[:, None, :] - p_arr[None, :, :]) ** 2, axis=2)
    contacts_4_5a = int(np.sum(d2_lp < 4.5**2))

    return {
        "ligand_buried_fraction": round(buried_frac, 4),
        "ligand_dsasa": round(sasa_apo - sasa_holo, 2),
        "ligand_sasa_holo": round(sasa_holo, 2),
        "ligand_contacts_4_5a": contacts_4_5a,
    }


def _parse_cdr_ranges(spec: str | set[int] | list[int]) -> set[int]:
    if not isinstance(spec, str):
        return {int(p) for p in spec}
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo.strip()), int(hi.strip()) + 1))
        else:
            out.add(int(part))
    return out


def measure_cdr_contact_fraction(
    cif_path: str | Path,
    cdr_positions: str | set[int] | list[int],
    *,
    binder_chain: str = "A",
    cutoff: float = 4.5,
) -> dict[str, float | int]:
    """Measure the fraction of binder-target heavy-atom contacts located on CDR residues.

    ``cdr_positions`` uses 1-indexed residue numbers (matching ``--cdr-positions``,
    e.g. ``"26-33,51-58,97-109"``). Returns ``cdr_contact_fraction`` in ``[0, 1]``
    so callers can verify that the majority of interface contacts come from CDRs.
    """
    cdr_set = _parse_cdr_ranges(cdr_positions)
    cdr_xyz: list[list[float]] = []
    fw_xyz: list[list[float]] = []
    tgt_xyz: list[list[float]] = []

    cols: list[str] = []
    in_atom = False
    for line in (
        Path(cif_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    ):
        s = line.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split()[0])
            continue
        if in_atom and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            row = dict(zip(cols, toks))
            el = row.get("_atom_site.type_symbol", "C").upper()
            if el == "H":
                continue
            try:
                xyz = [
                    float(row["_atom_site.Cartn_x"]),
                    float(row["_atom_site.Cartn_y"]),
                    float(row["_atom_site.Cartn_z"]),
                ]
            except (KeyError, ValueError):
                continue
            ch = row.get("_atom_site.auth_asym_id") or row.get(
                "_atom_site.label_asym_id", ""
            )
            if ch == binder_chain:
                res_s = row.get("_atom_site.label_seq_id") or row.get(
                    "_atom_site.auth_seq_id", "0"
                )
                try:
                    res_num = int(res_s)
                except ValueError:
                    res_num = -1
                if res_num in cdr_set:
                    cdr_xyz.append(xyz)
                else:
                    fw_xyz.append(xyz)
            else:
                tgt_xyz.append(xyz)
        elif (
            in_atom
            and (s.startswith("#") or s.startswith("loop_"))
            and (cdr_xyz or fw_xyz or tgt_xyz)
        ):
            break

    if not tgt_xyz or (not cdr_xyz and not fw_xyz):
        return {
            "cdr_contact_fraction": 0.0,
            "cdr_contact_atoms": 0,
            "framework_contact_atoms": 0,
            "total_contact_atoms": 0,
        }
    t_arr = np.asarray(tgt_xyz, dtype=np.float64)
    cdr_c = (
        int(
            (
                np.linalg.norm(
                    np.asarray(cdr_xyz, dtype=np.float64)[:, None, :]
                    - t_arr[None, :, :],
                    axis=-1,
                )
                < cutoff
            )
            .any(axis=1)
            .sum()
        )
        if cdr_xyz
        else 0
    )
    fw_c = (
        int(
            (
                np.linalg.norm(
                    np.asarray(fw_xyz, dtype=np.float64)[:, None, :]
                    - t_arr[None, :, :],
                    axis=-1,
                )
                < cutoff
            )
            .any(axis=1)
            .sum()
        )
        if fw_xyz
        else 0
    )
    tot = cdr_c + fw_c
    return {
        "cdr_contact_fraction": round(cdr_c / tot, 4) if tot else 0.0,
        "cdr_contact_atoms": cdr_c,
        "framework_contact_atoms": fw_c,
        "total_contact_atoms": tot,
    }


def _first_float(metrics: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        val = metrics.get(k)
        if val is None or val == "":
            continue
        try:
            f = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isnan(f):
            return f
    return None


def evaluate_design(
    metrics: dict[str, Any], preset: str | SuccessPreset = "panel-v1"
) -> tuple[bool, list[str]]:
    """Evaluate one design metrics dict against a ``SuccessPreset``.

    Returns ``(passed, failed_reasons)``.
    """
    spec = get_preset(preset) if isinstance(preset, str) else preset
    failures: list[str] = []

    iptm = _first_float(metrics, "iptm", "holo_iptm", "val_iptm", "best_iptm")
    plddt = _first_float(metrics, "plddt", "holo_plddt", "val_plddt", "binder_plddt")
    apo_plddt = _first_float(metrics, "apo_plddt", "apo_binder_plddt")
    rmsd = _first_float(metrics, "apo_holo_rmsd", "apo_rmsd", "ca_rmsd", "rmsd")
    rg = _first_float(metrics, "rg", "holo_rg", "binder_rg")
    ala = _first_float(metrics, "alanine_fraction", "ala_fraction")
    ipsae = _first_float(metrics, "ipsae", "holo_ipsae")
    buried = _first_float(metrics, "ligand_buried_fraction", "f_sasa_buried")
    nc_dist = _first_float(metrics, "cyclic_nc_distance", "nc_distance")
    cdr_frac = _first_float(metrics, "cdr_contact_fraction")

    if spec.min_iptm is not None and (iptm is None or iptm < spec.min_iptm):
        failures.append(f"iptm<{spec.min_iptm}")
    if spec.min_plddt is not None and (plddt is None or plddt < spec.min_plddt):
        failures.append(f"plddt<{spec.min_plddt}")
    if spec.min_apo_plddt is not None and (
        apo_plddt is None or apo_plddt < spec.min_apo_plddt
    ):
        failures.append(f"apo_plddt<{spec.min_apo_plddt}")
    if spec.max_apo_rmsd is not None and (rmsd is None or rmsd > spec.max_apo_rmsd):
        failures.append(f"rmsd>{spec.max_apo_rmsd}")
    if spec.max_rg is not None and rg is not None and rg > spec.max_rg:
        failures.append(f"rg>{spec.max_rg}")
    if (
        spec.max_alanine_fraction is not None
        and ala is not None
        and ala > spec.max_alanine_fraction
    ):
        failures.append(f"ala>{spec.max_alanine_fraction}")
    if spec.min_ipsae is not None and (ipsae is None or ipsae < spec.min_ipsae):
        failures.append(f"ipsae<{spec.min_ipsae}")
    if spec.min_ligand_buried_fraction is not None and (
        buried is None or buried < spec.min_ligand_buried_fraction
    ):
        failures.append(f"ligand_buried<{spec.min_ligand_buried_fraction}")
    if (
        spec.max_cyclic_nc_angstrom is not None
        and nc_dist is not None
        and nc_dist > spec.max_cyclic_nc_angstrom
    ):
        failures.append(f"cyclic_nc>{spec.max_cyclic_nc_angstrom}")
    if spec.min_cdr_contact_fraction is not None and (
        cdr_frac is None or cdr_frac < spec.min_cdr_contact_fraction
    ):
        failures.append(f"cdr_contacts<{spec.min_cdr_contact_fraction}")

    return len(failures) == 0, failures


def summarize_presets(
    records: list[dict[str, Any]], presets: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Compute pass counts and success rates across multiple presets."""
    names = presets or list(SUCCESS_PRESETS.keys())
    out: dict[str, dict[str, Any]] = {}
    n = len(records)
    for name in names:
        spec = get_preset(name)
        passed = sum(1 for r in records if evaluate_design(r, spec)[0])
        out[name] = {
            "reference": spec.reference,
            "passed": passed,
            "total": n,
            "success_rate": round(passed / n, 4) if n else 0.0,
            "thresholds": {
                k: v
                for k, v in asdict(spec).items()
                if v is not None and k not in ("name", "reference")
            },
        }
    return out


def _load_records(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "campaign" / "summary_all_runs.csv"
    if not csv_path.is_file():
        csv_path = run_dir / "summary_all_runs.csv"
    records: list[dict[str, Any]] = []
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                best_cyc = row.get("best_cycle")
                rec: dict[str, Any] = dict(row)
                if best_cyc not in (None, ""):
                    rec.setdefault(
                        "iptm",
                        row.get(f"cycle_{best_cyc}_iptm") or row.get("best_score"),
                    )
                    rec.setdefault("plddt", row.get(f"cycle_{best_cyc}_plddt"))
                    rec.setdefault("ipsae", row.get(f"cycle_{best_cyc}_ipsae"))
                records.append(rec)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a ProteinHunters-CUDA run under multiple literature success-rate presets."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="Campaign output directory (omit to list presets)",
    )
    parser.add_argument(
        "--preset",
        action="append",
        choices=sorted(SUCCESS_PRESETS),
        help="Preset(s) to evaluate (default: all)",
    )
    parser.add_argument(
        "--cdr-positions",
        help="1-indexed CDR ranges (e.g. 26-33,51-58,97-109) to compute cdr_contact_fraction from holo.cif",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )
    args = parser.parse_args(argv)

    if args.run_dir is None:
        if args.json:
            print(
                json.dumps({k: asdict(v) for k, v in SUCCESS_PRESETS.items()}, indent=2)
            )
        else:
            print("Available success-rate presets:")
            for name, spec in SUCCESS_PRESETS.items():
                fields = ", ".join(
                    f"{k}={v}"
                    for k, v in asdict(spec).items()
                    if v is not None and k not in ("name", "reference")
                )
                print(f"  {name:20s} | {spec.reference}\n{'':22s}   ({fields})")
        return 0

    records = _load_records(args.run_dir)
    if args.cdr_positions:
        for rec in records:
            sp = rec.get("structure_path") or rec.get("cif_path")
            if sp and Path(sp).is_file():
                rec.update(measure_cdr_contact_fraction(sp, args.cdr_positions))
    summary = summarize_presets(records, args.preset)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Success rates for {args.run_dir} (n={len(records)}):")
        for name, info in summary.items():
            pct = info["success_rate"] * 100.0
            print(
                f"  {name:20s} | {info['passed']:3d}/{info['total']:<3d} ({pct:5.1f}%)  — {info['reference']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
