"""Bounded lifetime and failure handling for a resident Torch MPNN worker."""

import json
import os
import select
import subprocess
import tempfile
import time
from pathlib import Path


class MpnnSession:
    def __init__(self, python, entrypoint, *, environment=None, timeout=120):
        self.python = str(Path(python).absolute())
        self.entrypoint = str(Path(entrypoint).resolve())
        self.environment = dict(os.environ if environment is None else environment)
        self.timeout = timeout
        self.process = None
        self.directory = None
        self.closed = False
        self.pending = bytearray()

    def _reply(self, timeout):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([self.process.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("MPNN worker response timed out")
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError("MPNN worker exited without a complete response")
            self.pending.extend(chunk)
            if len(self.pending) > 65536:
                raise RuntimeError("Oversized MPNN worker response")
        line, _, rest = self.pending.partition(b"\n")
        self.pending = bytearray(rest)
        return json.loads(line)

    def start(self):
        if self.closed:
            raise RuntimeError("MPNN session is closed")
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError("MPNN session exited")
            return self
        self.directory = tempfile.TemporaryDirectory(prefix="ph-mpnn-")
        self.log_path = Path(self.directory.name) / "startup.log"
        self.log = self.log_path.open("wb")
        try:
            self.process = subprocess.Popen(
                [
                    self.python,
                    str(Path(__file__).with_name("mpnn_server.py")),
                    self.entrypoint,
                ],
                env=self.environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                bufsize=0,
            )
            hello = self._reply(self.timeout)
            if hello.get("ready") is not True:
                raise RuntimeError(f"MPNN worker not ready: {hello}")
            self.hello = hello
        except BaseException as error:
            detail = self.log_path.read_text(errors="replace")[-4000:]
            self.close()
            raise RuntimeError(f"MPNN startup failed: {error}\n{detail}") from error
        return self

    def execute(self, command, log, *, timeout, environment, skip_backbones=False):
        if dict(environment) != self.environment:
            raise ValueError("Resident MPNN environment changed")
        if (
            str(Path(command[0]).absolute()) != self.python
            or str(Path(command[1]).resolve()) != self.entrypoint
        ):
            raise ValueError("Resident MPNN executable/entrypoint changed")
        self.start()
        request = (
            json.dumps(
                {
                    "command": command,
                    "log": str(Path(log).resolve()),
                    "skip_backbones": bool(skip_backbones),
                }
            ).encode()
            + b"\n"
        )
        try:
            view = memoryview(request)
            while view:
                count = self.process.stdin.write(view)
                if not count:
                    raise RuntimeError("MPNN worker closed input")
                view = view[count:]
            reply = self._reply(timeout)
            if reply.get("returncode") != 0:
                raise RuntimeError(f"MPNN request failed: {reply}")
        except BaseException:
            self.close()
            raise
        return reply

    def close(self):
        self.closed = True
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    stream.close()
        if hasattr(self, "log"):
            self.log.close()
        if self.directory is not None:
            self.directory.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
