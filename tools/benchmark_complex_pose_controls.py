"""Test whether deliberately displaced complex priors can inflate confidence."""

import argparse
import copy
import fcntl
from pathlib import Path

import gemmi

from proteinhunters.framework_template import FRAMEWORK_TEMPLATE_MODELS
from proteinhunters.layout import defaults
from proteinhunters.native import NativeSession
from tools.benchmark_complex_conditioning import (
    fold,
    idle_gpu,
    pose_agreement,
    read,
    save,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", default=",".join(sorted(FRAMEWORK_TEMPLATE_MODELS)))
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    environment = idle_gpu(args.gpu)
    cases = read(args.fixtures)["cases"]
    for model in args.models.split(","):
        if model not in FRAMEWORK_TEMPLATE_MODELS:
            parser.error("Pose controls require a template-capable model")
        directory = args.output / "pose-controls" / model
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            paths = defaults(model)
            worker = None
            try:
                for case in cases:
                    modes = (
                        "target_msa",
                        "fixed_complex_single",
                        "displaced_complex_single",
                    ) + (
                        ("framework_template_msa",)
                        if case["category"] == "antibody"
                        else ()
                    )
                    for mode in modes:
                        result_path = directory / f"{case['name']}-{mode}.json"
                        if result_path.exists():
                            continue
                        current = copy.deepcopy(case)
                        if mode == "displaced_complex_single":
                            structure = gemmi.read_structure(case["complex_reference"])
                            for residue in structure[0]["B"]:
                                for atom in residue:
                                    atom.pos.x += 50
                            reference = directory / (
                                case["name"] + "-displaced-reference.cif"
                            )
                            structure.make_mmcif_document().write_file(str(reference))
                            current["complex_reference"] = str(reference)
                        if worker is None:
                            worker = NativeSession(
                                paths["binary"],
                                paths["weights_root"],
                                model,
                                environment=environment,
                            )
                        try:
                            result = fold(
                                worker,
                                current,
                                case["sequence"],
                                "fixed_complex_single"
                                if mode == "displaced_complex_single"
                                else mode,
                                directory / f"{case['name']}-{mode}",
                            )
                            result["metrics"]["pose_rmsd_to_original_reference"] = (
                                pose_agreement(
                                    result["structure"], case["complex_reference"]
                                )
                            )
                            result.update(
                                complete=True,
                                model=model,
                                case=case["name"],
                                category=case["category"],
                                condition=mode,
                            )
                        except Exception as error:
                            result = {
                                "complete": False,
                                "model": model,
                                "case": case["name"],
                                "condition": mode,
                                "error": f"{type(error).__name__}: {error}",
                            }
                            worker.close()
                            worker = None
                        save(result_path, result)
                        print(
                            model,
                            case["name"],
                            mode,
                            result["complete"],
                            result.get("metrics", {}),
                            flush=True,
                        )
            finally:
                if worker is not None:
                    worker.close()


if __name__ == "__main__":
    main()
