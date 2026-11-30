"""Isolate AF3 validation template effects on the same preselected sequences.

Antibody MSAs are empty in both conditions; antigen evidence stays frozen.
The earlier template-assisted folds are reused only after checking their native
identity and replaying three paired apo/holo cases with the current predictor.
Workers wait for an unused physical GPU and share a per-case file lock queue.
"""

import argparse
import copy
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import gemmi
import numpy as np

from proteinhunters.constraints import _aligned_rmsd
from proteinhunters.layout import defaults
from proteinhunters.metrics import (
    binder_apo_holo_rmsd,
    binder_rg,
    interface_pae_scores,
    native_plddt,
)
from proteinhunters.native import NativeSession
from tools.audit_vhh_controls import assess
from tools.report_cdr_percentx import screening
from tools.validate_gpu import save_report, source_digest


def without_template(job):
    """Change only the antibody template; reject an MSA-confounded comparison."""
    out = copy.deepcopy(job)
    protein = out["sequences"][0]["protein"]
    if protein["id"] != "A" or protein.get("unpairedMsa") or protein.get("pairedMsa"):
        raise ValueError("Expected MSA-free antibody A")
    if not protein.get("templates"):
        raise ValueError("Expected the recorded framework template")
    protein["templates"] = []
    return out


def framework_rmsd(path, entry):
    observed = gemmi.read_structure(str(path))[0]["A"]
    template = gemmi.make_structure_from_block(
        gemmi.cif.read_string(entry["mmcif"]).sole_block()
    )[0]["A"]

    def ca(residue):
        atom = next(a for a in residue if a.name == "CA")
        return [atom.pos.x, atom.pos.y, atom.pos.z]

    xyz = np.asarray([ca(residue) for residue in observed])
    reference = np.asarray([ca(residue) for residue in template])
    return _aligned_rmsd(
        xyz[entry["queryIndices"]], reference[entry["templateIndices"]]
    )


def load_cases(study):
    fixtures = json.loads((study / "fixtures.json").read_text())
    parents = {c["name"]: c for c in fixtures["controls"]}
    cases = []
    for path in sorted(study.glob("*/assessment-template/report.json")):
        report = json.loads(path.read_text())
        if not report["all_complete"] or report["condition"] != "template":
            raise ValueError(
                "Incomplete or differently conditioned template predictions"
            )
        for row in report["cases"]:
            control = row["design"]["control"]
            case = copy.deepcopy(parents[control])
            case.pop("reference", None)
            case.update(
                name=row["case"], sequence=row["sequence"], design=row["design"]
            )
            cases.append((case, row, control))
    report = json.loads((study / "parents/template/report.json").read_text())
    if not report["all_complete"]:
        raise ValueError("Incomplete native parent controls")
    for row in report["cases"]:
        control = row["case"].removesuffix("-parent-control")
        case = copy.deepcopy(parents[control])
        case.update(name=row["case"], design=None)
        cases.append((case, row, control))
    if len(cases) != 165 or len({case["name"] for case, _, _ in cases}) != 165:
        raise ValueError("Expected 162 winners and three unchanged parents")
    return cases


def gpu_unused(uuid):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    return uuid not in {line.strip() for line in rows}


def verify_native(native, expected):
    if native["model"] != "alphafold3" or any(
        native[k] != v
        for k, v in (("seed", 111), ("recycles", 3), ("steps", 200), ("samples", 1))
    ):
        raise ValueError("AF3 inference parameters differ")
    for key in ("binary_sha256", "weights_sha256"):
        if native[key] != expected[key]:
            raise ValueError("AF3 binary/checkpoint changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study, output = args.study.resolve(), args.output.resolve()
    cases = load_cases(study)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cases").mkdir(exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    state = {
        "gpu": args.gpu,
        "stage": "waiting_for_free_gpu",
        "source_sha256": source_digest(root),
        "completed": [],
        "finished": False,
    }
    state_path = output / f"worker-gpu{args.gpu}.json"

    def done():
        return all(
            (output / "cases" / case["name"] / "result.json").exists()
            for case, _, _ in cases
        )

    if done():
        return
    save_report(state_path, state)
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid:
        parser.error("Expected one physical GPU")

    idle_since = None
    while True:
        if done():
            state.update(
                finished=True,
                stage="completed_by_other_worker",
                source_unchanged=state["source_sha256"] == source_digest(root),
            )
            save_report(state_path, state)
            return
        if gpu_unused(uuid):
            idle_since = time.monotonic() if idle_since is None else idle_since
            if time.monotonic() - idle_since >= 30:
                break
        else:
            idle_since = None
        time.sleep(10)
    state["stage"] = "running"
    save_report(state_path, state)
    paths = defaults("alphafold3")
    with NativeSession(
        paths["binary"],
        paths["weights_root"],
        "alphafold3",
        environment={**os.environ, "CUDA_VISIBLE_DEVICES": uuid},
    ) as worker:
        # Replay each parent's template-assisted pair before reusing the old arm.
        replays = []
        for case, old, _ in cases:
            if case["design"] is not None:
                continue
            for context in ("holo", "apo"):
                source = Path(old[context]["structure"]).parent
                expected = json.loads((source / "native.json").read_text())
                result = worker.predict(
                    (source / "prediction_input.json").read_bytes(),
                    output / f"replay-gpu{args.gpu}" / case["name"] / context,
                    seed=111,
                    recycles=3,
                    steps=200,
                    samples=1,
                )
                verify_native(result["provenance"], expected)
                if (
                    result["provenance"]["structure_sha256"]
                    != expected["structure_sha256"]
                ):
                    raise ValueError(
                        "Template-arm replay is not identical; cannot reuse it"
                    )
                replays.append(case["name"] + "/" + context)
        state["identical_template_replays"] = replays
        save_report(state_path, state)
        for case, old, control in cases:
            directory = output / "cases" / case["name"]
            directory.mkdir(exist_ok=True)
            with (directory / "worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (directory / "result.json").exists():
                    continue
                results, observations = {}, {}
                entry = case["framework_template"]["entry"]
                for context in ("holo", "apo"):
                    source = Path(old[context]["structure"]).parent
                    original = json.loads(
                        (source / "prediction_input.json").read_text()
                    )
                    if (
                        original["sequences"][0]["protein"]["templates"] != [entry]
                        or original["sequences"][0]["protein"]["sequence"]
                        != case["sequence"]
                    ):
                        raise ValueError(
                            "Recorded template/query differs from frozen evidence"
                        )
                    expected = json.loads((source / "native.json").read_text())
                    job = without_template(original)
                    result = worker.predict(
                        json.dumps(job).encode(),
                        directory / context,
                        seed=111,
                        recycles=3,
                        steps=200,
                        samples=1,
                    )
                    verify_native(result["provenance"], expected)
                    current = copy.deepcopy(case)
                    if context == "apo":
                        current["target"] = None
                    observations[context] = assess(result, current)
                    observations[context]["framework_to_parent_rmsd_angstrom"] = (
                        framework_rmsd(result["structure"], entry)
                    )
                    results[context] = result
                    np.savez_compressed(
                        directory / context / "pae.npz",
                        pae=np.asarray(result["confidence"]["pae"]),
                        token_chain_ids=np.asarray(
                            result["confidence"]["token_chain_ids"]
                        ),
                    )
                holo, apo = results["holo"], results["apo"]
                metrics = {
                    **interface_pae_scores(
                        np.asarray(holo["confidence"]["pae"]),
                        holo["confidence"]["token_chain_ids"],
                        "A",
                    ),
                    "iptm": holo["summary"]["iptm"],
                    "binder_plddt": native_plddt(holo["structure"], holo["confidence"])[
                        "binder_plddt"
                    ],
                    "complex_plddt": native_plddt(
                        holo["structure"], holo["confidence"]
                    )["plddt"],
                    "apo_binder_plddt": native_plddt(
                        apo["structure"], apo["confidence"]
                    )["binder_plddt"],
                    "binder_apo_holo_rmsd_angstrom": binder_apo_holo_rmsd(
                        holo["structure"], apo["structure"]
                    ),
                    "radius_of_gyration": binder_rg(
                        holo["structure"], case["sequence"]
                    ),
                }
                record = {
                    "case": case["name"],
                    "control": control,
                    "design": case["design"],
                    "sequence": case["sequence"],
                    "complete": True,
                    "source_sha256": state["source_sha256"],
                    "single": {
                        "metrics": metrics,
                        "numeric_screen_passed": screening(metrics, case["sequence"]),
                        **observations,
                    },
                    "template": old,
                }
                save_report(directory / "result.json", record)
                state["completed"].append(case["name"])
                save_report(state_path, state)
                print(
                    "DONE", case["name"], "query-only ipTM", metrics["iptm"], flush=True
                )
    state.update(
        finished=True,
        stage="finished",
        source_unchanged=state["source_sha256"] == source_digest(root),
    )
    save_report(state_path, state)


if __name__ == "__main__":
    main()
