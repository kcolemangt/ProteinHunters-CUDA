"""Exercise freshness checks with local Git remotes; network protocols are disabled."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOL = Path(__file__).resolve().parents[1] / "tools/check_upstream.py"


class UpstreamCheckTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="upstream-check-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.environment = {**os.environ, "GIT_ALLOW_PROTOCOL": "file"}
        self.work = self.root / "work"
        self.git("init", "--quiet", str(self.work))
        self.git("-C", str(self.work), "symbolic-ref", "HEAD", "refs/heads/main")
        self.commit("initial")
        self.pinned = self.git("-C", str(self.work), "rev-parse", "HEAD").strip()
        self.remotes = {}
        for name in ("cuda", "cpp"):
            remote = self.root / (name + ".git")
            self.git("init", "--quiet", "--bare", str(remote))
            self.git(
                "-C",
                str(self.work),
                "push",
                "--quiet",
                str(remote),
                "HEAD:refs/heads/main",
            )
            self.remotes[name] = str(remote)
        self.manifest = self.root / "upstream.json"

    def git(self, *arguments):
        return subprocess.check_output(
            ["git", *arguments], text=True, stderr=subprocess.PIPE, env=self.environment
        )

    def commit(self, message):
        self.git(
            "-C",
            str(self.work),
            "-c",
            "user.name=Freshness Test",
            "-c",
            "user.email=freshness@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            message,
        )

    def write_manifest(self, wrapped=False):
        upstream = {
            "repository": self.remotes["cuda"],
            "commit": self.pinned,
            "dependencies": {
                "cpp": {"repository": self.remotes["cpp"], "commit": self.pinned}
            },
        }
        value = (
            {
                "repository": "https://must-not-be-used.invalid/fork",
                "upstream": upstream,
            }
            if wrapped
            else upstream
        )
        self.manifest.write_text(json.dumps(value))

    def run_check(self):
        return subprocess.run(
            [sys.executable, str(TOOL), "--manifest", str(self.manifest)],
            capture_output=True,
            text=True,
            env=self.environment,
            check=False,
        )

    def test_current_direct_manifest_uses_main_even_when_head_differs(self):
        self.write_manifest()
        self.git(
            "--git-dir=" + self.remotes["cuda"],
            "symbolic-ref",
            "HEAD",
            "refs/heads/not-main",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cuda: current", result.stdout)
        self.assertIn("cpp: current", result.stdout)
        self.assertIn("head=" + self.pinned, result.stdout)

    def test_python_wrapped_manifest(self):
        self.write_manifest(wrapped=True)
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stale_dependency_is_nonzero_without_changing_pin(self):
        self.write_manifest()
        original = self.manifest.read_bytes()
        self.commit("advance cpp")
        latest = self.git("-C", str(self.work), "rev-parse", "HEAD").strip()
        self.git(
            "-C",
            str(self.work),
            "push",
            "--quiet",
            self.remotes["cpp"],
            "HEAD:refs/heads/main",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("cuda: current", result.stdout)
        self.assertIn(f"cpp: stale pinned={self.pinned} head={latest}", result.stdout)
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_remote_error_is_not_current(self):
        self.remotes["cpp"] = str(self.root / "missing.git")
        self.write_manifest()
        result = self.run_check()
        self.assertEqual(result.returncode, 2)
        self.assertIn("cpp: error", result.stderr)

    def test_missing_main_is_error(self):
        self.git(
            "--git-dir=" + self.remotes["cpp"], "update-ref", "-d", "refs/heads/main"
        )
        self.write_manifest()
        result = self.run_check()
        self.assertEqual(result.returncode, 2)
        self.assertIn("refs/heads/main", result.stderr)

    def test_timeout_is_bounded(self):
        spec = importlib.util.spec_from_file_location("freshness_tool", TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with (
            mock.patch.object(
                module.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired("git", 30),
            ) as run,
            self.assertRaisesRegex(RuntimeError, "timed out"),
        ):
            module.remote_head(self.remotes["cuda"])
        self.assertEqual(run.call_args.args[0][-1], "refs/heads/main")
        self.assertEqual(run.call_args.kwargs["timeout"], 30)


if __name__ == "__main__":
    unittest.main()
