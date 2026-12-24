"""Exercise the real host-only native server client against a fake queue worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time


def check(driver):
    with tempfile.TemporaryDirectory(prefix="cf-input-retention-") as temporary:
        root = Path(temporary)
        server = root / "server"
        server.mkdir()
        (server / "pid").write_text(str(os.getpid()))
        (server / "port").write_text("af3\n")
        (server / "model").write_text("af3\n")
        (server / "featurise").write_text("--no-weights\n--family=af3\n")
        saved = root / "snapshot"
        failures = []
        consumed = {}
        def worker():
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                jobs = list(server.glob("*.job"))
                if jobs:
                    job = jobs[0]
                    try:
                        lines = job.read_text().splitlines()
                        source = Path(lines[0])
                        assert not any(line.startswith("--save-input=") for line in lines[1:])
                        manifest = json.loads((saved / "featurizer_argv.json").read_text())
                        assert "--seed=7" in manifest and "--family=af3" in manifest
                        for name in ("model.idx", "model.bin", "template.pdb", "components.txt"):
                            consumed[name] = (source / name).read_bytes()
                            assert (saved / name).read_bytes() == consumed[name]
                    except Exception as error:
                        failures.append(repr(error))
                    job.with_suffix(".done").write_text("1" if failures else "0")
                    return
                time.sleep(.01)
            failures.append("No job submitted")
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        command = [str(driver), "--server=" + str(server), "--model=af3", "--sequence=ACDE:GGGG", "--save-input=" + str(saved), "--seed=7"]
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=25)
        thread.join(timeout=1)
        assert result.returncode == 0, (result.returncode, result.stdout, result.stderr, failures)
        assert consumed and not failures, failures
        before = {name: (saved / name).read_bytes() for name in consumed}
        existing = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=10)
        assert existing.returncode != 0 and "exist" in existing.stderr.lower(), existing.stderr
        assert before == {name: (saved / name).read_bytes() for name in consumed}
        for malformed in ("--save-input", "--save-input="):
            previous_jobs = set(server.glob("*.job"))
            submitted = []
            def finish_unexpected_job():
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    jobs = set(server.glob("*.job")) - previous_jobs
                    if jobs:
                        job = next(iter(jobs))
                        submitted.append(job)
                        job.with_suffix(".done").write_text("0")
                        return
                    time.sleep(.01)
            monitor = threading.Thread(target=finish_unexpected_job, daemon=True)
            monitor.start()
            invalid = subprocess.run([str(driver), "--server=" + str(server), "--model=af3", "--sequence=ACDE", malformed], cwd=root, capture_output=True, text=True, timeout=3)
            monitor.join(timeout=2)
            assert invalid.returncode != 0 and "--save-input" in invalid.stderr, (malformed, invalid.stdout, invalid.stderr)
            assert not submitted and set(server.glob("*.job")) == previous_jobs
            assert before == {name: (saved / name).read_bytes() for name in consumed}
        no_server = subprocess.run([str(driver), "--sequence=ACDE", "--save-input=" + str(root / "invalid")], cwd=root, capture_output=True, text=True, timeout=10)
        assert no_server.returncode != 0 and "--server" in no_server.stderr
        assert not (root / "invalid").exists()
        print("CPU fake-server retention: queued input bytes match snapshot; no overwrite; client-only flag")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    check(parser.parse_args().driver.resolve())
