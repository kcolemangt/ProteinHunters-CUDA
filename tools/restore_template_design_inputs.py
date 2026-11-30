"""Restore exact published query/MSA/template evidence into a fresh run folder."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from proteinhunters.framework_template import framework_template
from tools.report_all_designer_msa import CONTEXTS
from tools.validate_gpu import save_report, source_digest


def restore(report, output):
    if not report["execution_complete"]:
        raise ValueError("Restoration requires a completed published comparison")
    fixtures = copy.deepcopy(report["frozen_inputs"])
    if len(fixtures["controls"]) != 3 or {
        c["name"] for c in fixtures["controls"]
    } != set(CONTEXTS):
        raise ValueError("Expected the three published scaffold contexts")
    templates = {}
    for case in fixtures["controls"]:
        templates[case["name"]] = case["framework_template"]["entry"]["mmcif"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "templates").mkdir()
    for case in fixtures["controls"]:
        template = case["framework_template"]
        path = output / "templates" / (case["name"] + ".cif")
        path.write_text(templates[case["name"]])
        entry, info = framework_template(
            path,
            case["sequence"],
            case["annotation"]["regions"]["cdr"],
            chain="A",
            positions=case["annotation"]["regions"]["framework"],
        )
        if entry != template["entry"]:
            raise ValueError("Restored template changed mapping or coordinate bytes")
        template.update(path=str(path), chain="A", restored_source_info=info)
    save_report(output / "fixtures.json", fixtures)
    protocol = copy.deepcopy(report["protocol"])
    protocol.update(
        source_sha256=source_digest(Path(__file__).resolve().parents[1]),
        fixtures_sha256=hashlib.sha256(
            (output / "fixtures.json").read_bytes()
        ).hexdigest(),
        restored_from_source_sha256=report["source_sha256"],
    )
    save_report(output / "protocol.json", protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    restore(json.loads(args.report.read_text()), args.output.resolve())


if __name__ == "__main__":
    main()
