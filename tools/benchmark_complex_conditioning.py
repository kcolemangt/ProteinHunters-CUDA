"""Matched generation and refolding experiments for backbone complex templates.

Generation changes the conditioning recipe; assessment freezes each sequence.
All unsupported models and failed cases remain in the manifest/denominator.
"""

import argparse
import copy
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.layout import defaults
from proteinhunters.metrics import interface_pae_scores, native_plddt
from proteinhunters.model_catalog import MODELS
from proteinhunters.native import NativeSession
from proteinhunters.workflows.generate import binder_job
from tools.validate_gpu import execute, source_digest

ARMS = ("target_msa", "target_template_single", "complex_template_single")
VALIDATION_ARMS = (
    "target_msa",
    "all_single",
    "target_template_single",
    "fixed_complex_single",
    "design_complex_single",
)
SEEDS = (7, 11, 53)
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def idle_gpu(gpu):
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise ValueError("Expected one physical GPU")
    idle_since = None
    while True:
        busy = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            text=True,
        ).splitlines()
        if uuid not in busy:
            idle_since = idle_since or time.monotonic()
            if time.monotonic() - idle_since >= 30:
                return {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": uuid,
                    "PYTHONPATH": str(ROOT / "src"),
                }
        else:
            idle_since = None
        time.sleep(2)


def conditioned_job(case, mode, sequence=None):
    job = copy.deepcopy(case["job"])
    if sequence is not None:
        job = binder_job(job, sequence)
    for i, entity in enumerate(job["sequences"]):
        protein = entity["protein"]
        protein["templates"] = []
        protein["pairedMsa"] = ""
        if i == 0 or mode not in ("target_msa", "framework_template_msa"):
            protein["unpairedMsa"] = ""
    return job


def template_spec(case, mode, designed=None):
    if mode in ("target_msa", "all_single", "framework_template_msa"):
        return None
    reference = (
        designed if mode == "design_complex_single" else case["complex_reference"]
    )
    return {
        "mmcif": Path(reference).read_text(),
        "chain_map": {"B": "B"}
        if mode == "target_template_single"
        else {"A": "A", "B": "B"},
        "inter_chain": mode != "target_template_single",
    }


def summarize_generation(folder, case, model, arm, seed):
    summary = read(folder / "summary.json")
    performance = read(folder / "campaign/performance.json")
    candidates = [
        r for cycle in performance["cycles_detail"] for r in cycle["candidates"]
    ]
    if not summary["all_complete"] or len(candidates) != 8:
        raise ValueError("Incomplete four-cycle/two-sample generation budget")
    if case["category"] == "antibody":
        cdrs = set(case["cdr_indices"])
        for row in candidates:
            if any(
                aa != case["sequence"][i]
                for i, aa in enumerate(row["seq"])
                if i not in cdrs
            ):
                raise ValueError("Antibody framework identity changed")
    winner = max(candidates, key=lambda r: r["iptm"])
    target = conditioned_job(case, arm)["sequences"][1:]
    checked = 0
    for path in folder.glob("campaign/**/prediction_input.json"):
        job = read(path)
        if (len(job["sequences"]) > 1 and job["sequences"][1:] != target) or job[
            "sequences"
        ][0]["protein"].get("unpairedMsa"):
            raise ValueError("Changed target evidence or unexpected binder MSA")
        checked += 1
    if not checked:
        raise ValueError("Missing retained prediction inputs")
    return {
        "complete": True,
        "case": case["name"],
        "category": case["category"],
        "model": model,
        "arm": arm,
        "seed": seed,
        "candidates": len(candidates),
        "verified_prediction_inputs": checked,
        "sequence": winner["seq"],
        "design_iptm": winner["iptm"],
        "design_plddt": winner["plddt"],
        "structure": winner["cif"],
        "accepted_unique_sequences": summary["unique_accepted_sequences"],
        "campaign": str(folder),
    }


def generation(args, fixtures, environment):
    for model in args.models.split(","):
        directory = args.output / "generation" / model
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            jobs = [
                (case, seed, arm)
                for case in fixtures["cases"]
                for seed in SEEDS
                for arm in (
                    (
                        ARMS
                        + (
                            ("framework_template_msa",)
                            if case["category"] == "antibody"
                            else ()
                        )
                    )
                    if model in FRAMEWORK_TEMPLATE_MODELS
                    else ("target_msa",)
                )
            ]
            random.Random(111).shuffle(jobs)
            for case, seed, arm in jobs:
                name = f"{case['name']}-{arm}-s{seed}"
                result = directory / (name + ".json")
                if result.is_file():
                    continue
                folder = directory / name
                job = conditioned_job(case, arm)
                input_path = directory / "inputs" / (name + ".json")
                save(input_path, job)
                command = [sys.executable, "-m", "proteinhunters.workflows.generate"]
                spec = template_spec(case, arm)
                if spec:
                    spec_path = input_path.with_suffix(".template.json")
                    save(spec_path, spec)
                    command = [
                        sys.executable,
                        "-m",
                        "tools.run_conditioned_generation",
                        "--template-spec",
                        str(spec_path),
                    ]
                command += [
                    "--model",
                    model,
                    "--workflow",
                    "percent_x",
                    "--input",
                    str(input_path),
                    "--binder-type",
                    case["category"],
                    "--percent-x",
                    "100",
                    "--designs",
                    "1",
                    "--cycles",
                    "4",
                    "--mpnn-samples",
                    "2",
                    "--seed",
                    str(seed),
                    "--gpu",
                    str(args.gpu),
                    "--retention",
                    "debug",
                    "--generation-recycles",
                    "3",
                    "--output",
                    str(folder),
                ]
                if case["category"] == "antibody":
                    command += [
                        "--cdr-positions",
                        case["cdr_positions"],
                        "--cdr-percent-x",
                        "100",
                        "--no-framework-template",
                    ]
                if arm == "framework_template_msa":
                    command.remove("--no-framework-template")
                    command += [
                        "--framework-template",
                        case["framework_source"]["path"],
                        "--framework-template-chain",
                        case["framework_source"]["chain"],
                        "--framework-template-positions",
                        ",".join(
                            str(i + 1) for i in case["framework_entry"]["queryIndices"]
                        ),
                    ]
                if case["category"] == "protein":
                    command += ["--mpnn-seed", str(111 + 1000 * seed)]
                if model == "esmfold2":
                    command += ["--exact"]
                started = time.time()
                try:
                    code = execute(command, directory / (name + ".log"), 3600)
                    if code:
                        raise RuntimeError(f"Campaign exit {code}; see retained log")
                    row = summarize_generation(folder, case, model, arm, seed)
                except Exception as error:
                    row = {
                        "complete": False,
                        "model": model,
                        "case": case["name"],
                        "arm": arm,
                        "seed": seed,
                        "category": case["category"],
                        "error": f"{type(error).__name__}: {error}",
                    }
                row["seconds"] = time.time() - started
                save(result, row)
                print(
                    "GEN",
                    model,
                    name,
                    row["complete"],
                    row.get("design_iptm", row.get("error")),
                    flush=True,
                )


def pose_agreement(prediction, reference):
    def ca(path, chain):
        structure = gemmi.read_structure(str(path))
        return np.asarray(
            [
                [a.pos.x, a.pos.y, a.pos.z]
                for r in structure[0][chain]
                for a in r
                if a.name == "CA"
            ]
        )

    a, b = ca(prediction, "B"), ca(reference, "B")
    if a.shape != b.shape:
        raise ValueError("Target mapping changed")
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    binder, original = ca(prediction, "A"), ca(reference, "A")
    if binder.shape != original.shape:
        raise ValueError("Binder mapping changed")
    transformed = (binder - a.mean(0)) @ rotation + b.mean(0)
    return float(np.sqrt(np.mean(np.sum((transformed - original) ** 2, axis=1))))


def fold(worker, case, sequence, arm, folder, *, designed=None, common=False):
    job = conditioned_job(case, arm, sequence)
    specification = template_spec(case, arm, designed)
    if (common or arm == "framework_template_msa") and case["category"] == "antibody":
        # Common assessor evidence is fixed across all generation arms.
        job["sequences"][0]["protein"]["templates"] = [case["framework_entry"]]
    result = worker.predict(
        json.dumps(job, allow_nan=False).encode(),
        folder,
        seed=111,
        recycles=3,
        steps=200,
        samples=1,
        structural_template=specification,
    )
    confidence = result["confidence"]
    scores = native_plddt(result["structure"], confidence)
    scores.update(
        interface_pae_scores(
            np.asarray(confidence["pae"]), confidence["token_chain_ids"], "A"
        )
    )
    scores["iptm"] = result["summary"]["iptm"]
    scores["pose_rmsd_to_fixed_prior"] = pose_agreement(
        result["structure"], case["complex_reference"]
    )
    if designed:
        scores["pose_rmsd_to_designed_complex"] = pose_agreement(
            result["structure"], designed
        )
    np.savez_compressed(
        folder / "pae.npz",
        pae=confidence["pae"],
        token_chain_ids=confidence["token_chain_ids"],
    )
    return {
        "metrics": scores,
        "structure": str(result["structure"]),
        "provenance": result["provenance"],
    }


def assessment(args, fixtures, environment):
    cases = {c["name"]: c for c in fixtures["cases"]}
    if args.stage == "common-assessment":
        models = ["alphafold3"]
        rows = [read(p) for p in (args.output / "generation").glob("*/*.json")]
        rows = [r for r in rows if r.get("complete")]
    else:
        models = args.models.split(",")
        rows = [read(p) for p in (args.output / "generation/boltz2").glob("*.json")]
        if len(rows) != sum(
            (4 if c["category"] == "antibody" else 3) * len(SEEDS)
            for c in cases.values()
        ) or not all(r.get("complete") for r in rows):
            raise ValueError(
                "Shared validation panel requires every Boltz2 generation winner"
            )
    for model in models:
        directory = args.output / args.stage / model
        directory.mkdir(parents=True, exist_ok=True)
        paths = defaults(model)
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            worker = None
            try:
                for row in rows:
                    case = cases[row["case"]]
                    if args.stage == "common-assessment":
                        modes = ("target_msa",)
                    elif model not in FRAMEWORK_TEMPLATE_MODELS:
                        modes = ("target_msa", "all_single")
                    else:
                        modes = VALIDATION_ARMS + (
                            ("framework_template_msa",)
                            if case["category"] == "antibody"
                            else ()
                        )
                    for mode in modes:
                        name = f"{row['model']}-{row['case']}-{row['arm']}-s{row['seed']}-{mode}"
                        destination = directory / (name + ".json")
                        if destination.exists():
                            continue
                        if worker is None:
                            worker = NativeSession(
                                paths["binary"],
                                paths["weights_root"],
                                model,
                                environment=environment,
                                exact=model == "esmfold2",
                            )
                        try:
                            result = fold(
                                worker,
                                case,
                                row["sequence"],
                                mode,
                                directory / name,
                                designed=row["structure"],
                                common=args.stage == "common-assessment",
                            )
                            result.update(
                                complete=True,
                                source=row,
                                validator=model,
                                condition=mode,
                                category=case["category"],
                            )
                        except Exception as error:
                            result = {
                                "complete": False,
                                "source": row,
                                "validator": model,
                                "condition": mode,
                                "category": case["category"],
                                "error": f"{type(error).__name__}: {error}",
                            }
                            worker.close()
                            worker = None
                        save(destination, result)
                        print(
                            args.stage,
                            model,
                            name,
                            result["complete"],
                            result.get("metrics", {}).get("iptm", result.get("error")),
                            flush=True,
                        )
            finally:
                if worker is not None:
                    worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--stage",
        choices=("generation", "common-assessment", "validation"),
        required=True,
    )
    args = parser.parse_args()
    if set(args.models.split(",")) - MODELS.keys():
        parser.error("Unknown model")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = read(args.fixtures)
    source = source_digest(ROOT)
    state = {
        "stage": args.stage,
        "gpu": args.gpu,
        "source_sha256": source,
        "started_unix": time.time(),
        "finished": False,
    }
    state_path = args.output / f"{args.stage}-gpu{args.gpu}.json"
    save(state_path, state)
    environment = idle_gpu(args.gpu)
    if args.stage == "generation":
        generation(args, fixtures, environment)
    else:
        assessment(args, fixtures, environment)
    state.update(
        finished=True,
        source_unchanged=source == source_digest(ROOT),
        finished_unix=time.time(),
    )
    save(state_path, state)
    if not state["source_unchanged"]:
        raise SystemExit("Source changed during benchmark")


if __name__ == "__main__":
    main()
