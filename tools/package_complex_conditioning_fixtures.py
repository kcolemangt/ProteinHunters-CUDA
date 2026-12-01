"""Pack or restore frozen scientific inputs without weights or prediction arrays."""

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path

import gemmi


def pack(fixtures, experimental=None):
    fixtures = copy.deepcopy(fixtures)
    resources = {}

    def retain(path):
        raw = Path(path).read_bytes()
        text = raw.decode()
        gemmi.cif.read_string(text).sole_block()
        identity = hashlib.sha256(raw).hexdigest()
        resources[identity] = text
        return identity

    for case in fixtures["cases"]:
        case["complex_reference"] = retain(case["complex_reference"])
        if case.get("framework_source"):
            case["framework_source"]["path"] = retain(case["framework_source"]["path"])
    return {
        "schema_version": 1,
        "fixtures": fixtures,
        "experimental_pose_references": experimental,
        "mmcif_by_sha256": resources,
    }


def unpack(bundle, output):
    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported frozen-input schema")
    for identity, text in bundle["mmcif_by_sha256"].items():
        if hashlib.sha256(text.encode()).hexdigest() != identity:
            raise ValueError("Frozen structure checksum mismatch")
    fixtures = copy.deepcopy(bundle["fixtures"])
    resources = bundle["mmcif_by_sha256"]
    for case in fixtures["cases"]:
        if case["complex_reference"] not in resources:
            raise ValueError("Missing frozen complex structure")
        if (
            case.get("framework_source")
            and case["framework_source"]["path"] not in resources
        ):
            raise ValueError("Missing frozen framework structure")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    references = output / "references"
    references.mkdir()
    for identity, text in resources.items():
        (references / (identity + ".cif")).write_bytes(text.encode())
    for case in fixtures["cases"]:
        case["complex_reference"] = str(
            references / (case["complex_reference"] + ".cif")
        )
        if case.get("framework_source"):
            case["framework_source"]["path"] = str(
                references / (case["framework_source"]["path"] + ".cif")
            )
    (output / "fixtures.json").write_text(json.dumps(fixtures, indent=2) + "\n")
    if bundle.get("experimental_pose_references"):
        (output / "experimental-pose-references.json").write_text(
            json.dumps(bundle["experimental_pose_references"], indent=2) + "\n"
        )
    return fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixtures", type=Path, help="Pack an existing fixtures JSON")
    group.add_argument("--bundle", type=Path, help="Restore a frozen .json.gz bundle")
    parser.add_argument("--experimental-references", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite output")
    if args.fixtures:
        experimental = (
            json.loads(args.experimental_references.read_text())
            if args.experimental_references
            else None
        )
        bundle = pack(json.loads(args.fixtures.read_text()), experimental)
        raw = json.dumps(
            bundle, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        args.output.write_bytes(gzip.compress(raw, mtime=0))
    else:
        if args.experimental_references:
            parser.error("--experimental-references is only used while packing")
        unpack(json.loads(gzip.decompress(args.bundle.read_bytes())), args.output)


if __name__ == "__main__":
    main()
