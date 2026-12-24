"""Write the GPU check record for tools/run_gpu_checks.sh.

Kept separate from the CPU record because a local CPU run cannot establish any
GPU result, and because the two are reported separately with the release.
"""

import datetime
import json
import pathlib
import re
import subprocess
import sys

COUNTS = re.compile(r"(\d+) (passed|failed|skipped|error)")


def pytest_counts(log):
    """Recover the pass/fail/skip tallies from a pytest log's summary line."""
    try:
        text = log.read_text()
    except OSError:
        return None
    for line in reversed(text.splitlines()):
        found = COUNTS.findall(line)
        if found:
            return {word: int(number) for number, word in found}
    return None


def matrix_summary(directory):
    """Summarise validate_gpu.py's own report.

    That report records `complete`, `returncode` and `accepted` per case rather
    than a status string. A case passes when it ran to completion with a zero
    return code; `accepted` is reported separately, because validate_gpu.py is
    an execution gate that deliberately retains rejected designs.
    """
    report = directory / "report.json"
    if not report.is_file():
        return None
    try:
        data = json.loads(report.read_text())
    except (OSError, ValueError):
        return None
    cases = data.get("cases")
    if not isinstance(cases, list):
        return None
    passed = [
        c
        for c in cases
        if isinstance(c, dict) and c.get("complete") and c.get("returncode") == 0
    ]
    return {
        "cases": len(cases),
        "passed": len(passed),
        "failed": len(cases) - len(passed),
        "accepted": sum(1 for c in passed if c.get("accepted")),
        "excluded": len(data.get("excluded") or []),
        "all_complete": bool(data.get("all_complete")),
        "failures": [
            c.get("case")
            for c in cases
            if isinstance(c, dict)
            and not (c.get("complete") and c.get("returncode") == 0)
        ][:20],
    }


def gpu_name(gpu):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout
    except OSError:
        return None
    for line in out.splitlines():
        uuid, _, name = line.partition(", ")
        if gpu in (uuid.strip(), name.strip()):
            return name.strip()
    return None


def source_identity(directory):
    """Tie the result to a revision.

    validate_gpu.py already hashes every src/**/*.py into its report. That
    digest, not the checkout path, is what says which source ran: a working
    tree and a release commit with the same digest ran the same code. The
    native workers are built separately and are not covered by it.
    """
    report = directory / "report.json"
    if not report.is_file():
        return None
    try:
        digest = json.loads(report.read_text()).get("source_sha256")
    except (OSError, ValueError):
        return None
    return {
        "source_sha256": digest,
        "covers": "src/**/*.py only; native workers are built separately",
    }


USAGE = "usage: make_gpu_record.py <run-directory> <gpu-uuid-or-index>"


def main():
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        print(USAGE, file=sys.stderr)
        return 0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2
    base, gpu = pathlib.Path(sys.argv[1]), sys.argv[2]
    if not (base / "results.tsv").is_file():
        print(
            f"{base}/results.tsv not found; give a run_gpu_checks.sh output directory",
            file=sys.stderr,
        )
        return 2
    checks = []
    for line in (base / "results.tsv").read_text().splitlines():
        name, status, seconds, log = line.split("\t")
        entry = {"name": name, "status": status, "seconds": int(seconds)}
        if status == "skipped":
            entry["reason"] = log
        else:
            entry["log"] = f"logs/{log}"
            counts = pytest_counts(base / "logs" / log)
            if counts:
                entry["tests"] = counts
        checks.append(entry)

    record = {
        "record": "ProteinHunters-CUDA GPU checks",
        "gpu": gpu,
        "gpu_name": gpu_name(gpu),
        "checked_at": datetime.datetime.now()
        .astimezone()
        .isoformat(timespec="seconds"),
        "scope": (
            "Opt-in GPU checks from docs/release.md, run on one card. These are "
            "execution and numerical checks; they do not establish binder quality."
        ),
        "source": source_identity(base / "matrix"),
        "matrix": matrix_summary(base / "matrix"),
        "summary": {
            "passed": sum(c["status"] == "passed" for c in checks),
            "failed": sum(c["status"] == "failed" for c in checks),
            "skipped": sum(c["status"] == "skipped" for c in checks),
            "total": len(checks),
        },
        "checks": checks,
    }
    out = base / "gpu-check-record.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    summary = record["summary"]
    print(
        f"\n== {summary['passed']} passed / {summary['failed']} failed / "
        f"{summary['skipped']} skipped / {summary['total']} recorded"
    )
    print("record:", out)
    return None


if __name__ == "__main__":
    sys.exit(main())
