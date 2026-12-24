"""Write the release verification record for tools/run_release_checks.sh.

The record names the commit, the interpreters, the artifact checksums and every
check's outcome. Checks that were not run are listed explicitly, because a local
CPU run cannot establish the GPU results.
"""

import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import tarfile

NOT_RUN = [
    "GPU gradient conditioning regressions (tests/test_gradient_conditioning_gpu.py): "
    "needs PH_TEST_CONDITIONING_GPU and workers built by tools/build_gradients.sh",
    "full prediction/generation GPU matrix",
    "end-to-end design stability qualification "
    "(docs/release.md 'Gradient and design stability before recipe promotion')",
]

REPRODUCIBILITY = (
    "SOURCE_DATE_EPOCH is pinned to the commit time. artifact_sha256 records the "
    "exact built distributions. artifact_content_sha256 separately records sorted "
    "source-archive file paths and bytes. This script does not compare independent "
    "builds for byte reproducibility."
)


def interpreter_version(python):
    try:
        out = subprocess.run(
            [python, "-V"], check=False, capture_output=True, text=True
        ).stdout
    except OSError:
        return None
    return out.strip() or None


def sdist_content_sha256(path):
    """Hash the sorted extracted member paths and bytes, ignoring archive metadata."""
    digest = hashlib.sha256()
    with tarfile.open(path) as archive:
        members = sorted(
            (m for m in archive.getmembers() if m.isfile()), key=lambda m: m.name
        )
        for member in members:
            relative = (
                member.name.split("/", 1)[1] if "/" in member.name else member.name
            )
            digest.update(relative.encode())
            digest.update(archive.extractfile(member).read())
    return digest.hexdigest()


def main():
    commit, base = sys.argv[1], pathlib.Path(sys.argv[2])
    checks = []
    for line in (base / "results.tsv").read_text().splitlines():
        name, status, seconds, log = line.split("\t")
        checks.append(
            {
                "name": name,
                "status": status,
                "seconds": int(seconds),
                "log": log if status == "skipped" else f"logs/{log}",
            }
        )

    distributions = sorted(
        list((base / "dist").glob("*.whl")) + list((base / "dist").glob("*.tar.gz"))
    )
    record = {
        "record": "ProteinHunters-CUDA release verification",
        "commit": commit,
        "checked_at": datetime.datetime.now()
        .astimezone()
        .isoformat(timespec="seconds"),
        "scope": (
            "CPU checks from docs/release.md 'Reproducing checks', run against a clean "
            "clone of the commit. Local success does not establish the GPU checks."
        ),
        "interpreters": {
            "wheel environment": interpreter_version(
                str(base / "wheel-env/bin/python")
            ),
            "python 3.9 floor": interpreter_version(str(base / "py39-env/bin/python")),
            "uv": subprocess.run(
                ["uv", "--version"], check=False, capture_output=True, text=True
            ).stdout.strip(),
        },
        "artifact_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in distributions
        },
        "artifact_content_sha256": {
            path.name: sdist_content_sha256(path)
            for path in distributions
            if path.name.endswith(".tar.gz")
        },
        "reproducibility": REPRODUCIBILITY,
        "not_run": NOT_RUN,
        "summary": {
            "passed": sum(c["status"] == "passed" for c in checks),
            "failed": sum(c["status"] == "failed" for c in checks),
            "skipped": sum(c["status"] == "skipped" for c in checks),
            "total": len(checks),
        },
        "checks": checks,
    }
    out = base / "release-check-record.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    summary = record["summary"]
    print(
        f"\n== {summary['passed']} passed / {summary['failed']} failed / "
        f"{summary['skipped']} skipped / {summary['total']} recorded"
    )
    print("record:", out)
    return int(summary["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
