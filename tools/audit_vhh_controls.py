"""Audit native VHH predictions against unchanged and experimental controls.

Input fixtures contain explicit sequence-indexed region masks and optional
experimental CA coordinates. References are used only for assessment, never
as predictor templates. Scores are retained on their original 0–100 scale.
Each model runs fast/3 recycles for all cases; apo cases additionally
run fast/10 recycles and exact/3 recycles to separate sampling-budget and
precision effects. This is an implementation sanity check, not a held-out test.
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters.constraints import _aligned_rmsd
from proteinhunters.job_spec import build
from proteinhunters.layout import defaults
from proteinhunters.metrics import native_plddt
from proteinhunters.model_catalog import MODELS
from proteinhunters.msa import DEFAULT_CACHE, MSASearch, validate_a3m
from proteinhunters.native import NativeSession, sha256
from tools.validate_gpu import save_report, source_digest


def validate_regions(case):
    """Reject overlapping or incomplete framework/CDR partitions before scoring."""
    regions = case["annotation"]["regions"]
    whole = set(range(len(case["sequence"])))
    for positions in regions.values():
        if len(set(positions)) != len(positions) or not set(positions) <= whole:
            raise ValueError("Malformed structural region mask")
    if set(regions["whole"]) != whole:
        raise ValueError("Whole region must cover the full sequence")
    if "framework" in regions:
        framework, cdr, domain = (
            set(regions[key]) for key in ("framework", "cdr", "domain")
        )
        extensions = set(regions["extensions"])
        if framework & cdr or framework | cdr != domain:
            raise ValueError("Framework and CDR must partition the domain")
        if domain & extensions or domain | extensions != whole:
            raise ValueError("Domain and extensions must partition the sequence")


def add_alignment(case, search, output, max_rows):
    """Search a fixed control sequence; never use this to redesign its binder."""
    text, provenance = search.fetch(case["sequence"], output)
    records = []
    for line in text.splitlines():
        if line.startswith(">"):
            records.append([line])
        elif records and line.strip() and not line.startswith("#"):
            records[-1].append(line)
    alignment = "\n".join(line for row in records[:max_rows] for line in row) + "\n"
    rows = validate_a3m(alignment, case["sequence"])
    case["unpaired_msa"] = alignment
    case["msa_provenance"] = {
        **provenance,
        "rows_used": rows,
        "used_sha256": hashlib.sha256(alignment.encode()).hexdigest(),
    }


def prediction_job(case):
    # The design builder requires a target; apo prediction removes that entity,
    # following workflows.predict rather than enabling unconditional generation.
    job = build(binder_sequence=case["sequence"], targets=[case.get("target") or "AAA"])
    if not case.get("target"):
        job["sequences"] = job["sequences"][:1]
    if case.get("unpaired_msa"):
        validate_a3m(case["unpaired_msa"], case["sequence"])
        job["sequences"][0]["protein"]["unpairedMsa"] = case["unpaired_msa"]
    if case.get("target_msa"):
        validate_a3m(case["target_msa"], case["target"])
        job["sequences"][1]["protein"]["unpairedMsa"] = case["target_msa"]
    return job


def assess(result, case, *, rmsd_regions=("whole", "framework", "cdr")):
    """Use verified raw atom confidence and matching CA coordinates by position."""
    validate_regions(case)
    native_plddt(result["structure"], result["confidence"])
    st = gemmi.read_structure(str(result["structure"]))
    sequence, scores, ca, ca_scores = [], [], [], []
    confidence = result["confidence"]["atom_plddts"]
    index = 0
    for chain in st[0]:
        for residue in chain:
            atoms = list(residue)
            values = confidence[index : index + len(atoms)]
            index += len(atoms)
            if chain.name != "A":
                continue
            sequence.append(
                gemmi.find_tabulated_residue(residue.name).one_letter_code.upper()
            )
            scores.append(values)
            hits = [
                (atom, value) for atom, value in zip(atoms, values) if atom.name == "CA"
            ]
            if len(hits) != 1:
                raise ValueError("One CA per binder residue is required")
            atom, value = hits[0]
            ca.append([atom.pos.x, atom.pos.y, atom.pos.z])
            ca_scores.append(value)
    if "".join(sequence) != case["sequence"]:
        raise ValueError("Output residue identities/order differ from the input")
    regions = {}
    for name, positions in case["annotation"]["regions"].items():
        if not positions:
            continue
        atoms = [value for position in positions for value in scores[position]]
        regions[name] = {
            "residues": len(positions),
            "mean_atom_plddt": float(np.mean(atoms)),
            "mean_ca_plddt": float(np.mean([ca_scores[p] for p in positions])),
        }
    xyz = np.asarray(ca, dtype=float)
    distances = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    reference = case.get("reference")
    rmsd = {}
    if reference:
        positions = reference["indices"]
        reference_xyz = np.asarray(reference["ca"])
        if (
            len(set(positions)) != len(positions)
            or not set(positions) <= set(range(len(sequence)))
            or reference_xyz.shape != (len(positions), 3)
            or not np.isfinite(reference_xyz).all()
        ):
            raise ValueError("Malformed experimental coordinate mapping")
        for region in rmsd_regions:
            eligible = set(case["annotation"]["regions"][region])
            selected = [
                i for i, position in enumerate(positions) if position in eligible
            ]
            if len(selected) >= 3:
                rmsd[region + "_ca_rmsd_angstrom"] = _aligned_rmsd(
                    xyz[[positions[i] for i in selected]], reference_xyz[selected]
                )
    return {
        "regions": regions,
        "experimental_ca_rmsd": rmsd,
        "ca_neighbor_distance_mean_angstrom": float(np.mean(distances)),
        "ca_neighbor_distance_max_angstrom": float(np.max(distances)),
        "structure": str(result["structure"]),
        "summary_confidence": result["summary"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--protocols", default="fast3,fast10,exact3")
    parser.add_argument("--controls", help="Comma-separated fixture names; default all")
    parser.add_argument(
        "--msa-auto", action="store_true", help="Search fixed control sequences"
    )
    parser.add_argument("--msa-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--msa-search-binary", type=Path)
    parser.add_argument("--msa-max-rows", type=int, default=1024)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    models = args.models.split(",")
    protocols = args.protocols.split(",")
    if set(protocols) - {"fast3", "fast10", "exact3"} or len(set(protocols)) != len(
        protocols
    ):
        parser.error("Choose nonduplicate fast3, fast10 or exact3 protocols")
    if set(models) - MODELS.keys() or args.gpu < 0 or len(set(models)) != len(models):
        parser.error("Unknown/duplicate model or invalid GPU")
    fixtures = copy.deepcopy(json.loads(args.fixtures.read_text()))
    if args.msa_max_rows < 1:
        parser.error("MSA maximum rows must be positive")
    if args.controls:
        names = args.controls.split(",")
        known = {case["name"] for case in fixtures["controls"]}
        if set(names) - known or len(set(names)) != len(names):
            parser.error("Unknown or duplicate control name")
        fixtures["controls"] = [c for c in fixtures["controls"] if c["name"] in names]
    for case in fixtures["controls"]:
        validate_regions(case)
    if not fixtures["controls"]:
        parser.error("At least one control is required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.msa_auto:
        if any(case.get("target") for case in fixtures["controls"]):
            parser.error("Automatic control MSA search currently requires apo fixtures")
        search = MSASearch(
            args.msa_search_binary or defaults()["msa_search_binary"],
            cache=args.msa_cache,
        )
        for case in fixtures["controls"]:
            add_alignment(
                case, search, output / "msa-search" / case["name"], args.msa_max_rows
            )
        fixtures["msa"] = "Fixed-query unpaired search; maximum input rows " + str(
            args.msa_max_rows
        )
    save_report(output / "fixtures.json", fixtures)
    root = Path(__file__).resolve().parents[1]
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    report = {
        "scope": fixtures["scope"],
        "source_sha256": source_digest(root),
        "fixtures_sha256": sha256(args.fixtures),
        "resolved_fixtures_sha256": sha256(output / "fixtures.json"),
        "gpu": args.gpu,
        "gpu_uuid": gpu,
        "seed": 111,
        "diffusion_steps": 200,
        "msa": fixtures.get("msa", "query only for all chains"),
        "protocols": protocols,
        "templates": "none",
        "cases": [],
        "all_complete": False,
    }
    save_report(output / "report.json", report)
    for model in models:
        paths = defaults(model)
        for exact in (False, True):
            budgets = [
                n
                for n in ([3] if exact else [3, 10])
                if ("exact" if exact else "fast") + str(n) in protocols
            ]
            if not budgets:
                continue
            try:
                with NativeSession(
                    paths["binary"],
                    paths["weights_root"],
                    model,
                    exact=exact,
                    environment=environment,
                ) as worker:
                    for recycles in budgets:
                        for case in fixtures["controls"]:
                            if (exact or recycles == 10) and case.get("target"):
                                continue
                            name = f"{model}-{'exact' if exact else 'fast'}-r{recycles}-{case['name']}"
                            row = {
                                "case": name,
                                "model": model,
                                "precision": "exact" if exact else "fast",
                                "recycles": recycles,
                                "control": case["name"],
                                "category": case["category"],
                                "experimental_reference": case["reference"]["pdb"]
                                if case.get("reference")
                                else None,
                                "complete": False,
                            }
                            started = time.perf_counter()
                            try:
                                job = prediction_job(case)
                                result = worker.predict(
                                    json.dumps(job).encode(),
                                    output / name,
                                    seed=111,
                                    recycles=recycles,
                                    steps=200,
                                    samples=1,
                                )
                                row.update(
                                    assess(result, case),
                                    complete=True,
                                    native_seconds=result["provenance"][
                                        "client_seconds"
                                    ],
                                )
                            except Exception as error:
                                row["error"] = f"{type(error).__name__}: {error}"
                            row["seconds"] = time.perf_counter() - started
                            report["cases"].append(row)
                            save_report(output / "report.json", report)
                            whole = (
                                row.get("regions", {})
                                .get("whole", {})
                                .get("mean_ca_plddt")
                            )
                            print(
                                f"{'DONE' if row['complete'] else 'FAIL'} {name}: CA pLDDT={whole}",
                                flush=True,
                            )
            except Exception as error:
                report["cases"].append(
                    {
                        "model": model,
                        "precision": "exact" if exact else "fast",
                        "complete": False,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                save_report(output / "report.json", report)
    report["source_unchanged"] = source_digest(root) == report["source_sha256"]
    apo = sum(not case.get("target") for case in fixtures["controls"])
    report["expected_cases"] = len(models) * sum(
        len(fixtures["controls"]) if protocol == "fast3" else apo
        for protocol in protocols
    )
    report["all_complete"] = (
        report["source_unchanged"]
        and len(report["cases"]) == report["expected_cases"]
        and all(case["complete"] for case in report["cases"])
    )
    save_report(output / "report.json", report)
    if not report["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
