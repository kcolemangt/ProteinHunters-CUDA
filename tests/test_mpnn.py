import json
import os
import sys

import pytest
from budgets import PATIENT

from proteinhunters.mpnn import MpnnSession


def stub(tmp_path):
    (tmp_path / "torch.py").write_text("""import json
reads = 0
class cuda:
 @staticmethod
 def is_available():return False

def load(path,*args,**kwargs):
 global reads
 reads += 1
 if hasattr(path,'read'):return json.load(path)
 with open(path) as f:return json.load(f)
""")
    for module in ["data_utils", "model_utils", "sc_utils"]:
        (tmp_path / f"{module}.py").write_text("")
    entry = tmp_path / "run.py"
    entry.write_text("""import sys,json,torch
value=torch.load(sys.argv[1],map_location='cpu')
print(json.dumps({'value':value,'reads':torch.reads}))
""")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text('{"weight":1}')
    return entry, checkpoint


def test_worker_reuses_weights_but_invalidates_changed_content(tmp_path):
    entry, checkpoint = stub(tmp_path)
    env = dict(os.environ)
    command = [sys.executable, str(entry), str(checkpoint)]
    with MpnnSession(sys.executable, entry, environment=env, timeout=PATIENT) as worker:
        first = worker.execute(
            command, tmp_path / "first.log", timeout=PATIENT, environment=env
        )
        second = worker.execute(
            command, tmp_path / "second.log", timeout=PATIENT, environment=env
        )
        assert first["pid"] == second["pid"]
        import hashlib

        assert (
            second["checkpoint_hashes"][str(checkpoint)]
            == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )
        assert first["io"]["checkpoint_read_bytes"] == checkpoint.stat().st_size
        assert second["io"]["checkpoint_read_bytes"] == checkpoint.stat().st_size
        assert json.loads((tmp_path / "second.log").read_text())["reads"] == 1
        checkpoint.write_text('{"weight":2}')
        worker.execute(
            command, tmp_path / "third.log", timeout=PATIENT, environment=env
        )
        result = json.loads((tmp_path / "third.log").read_text())
        assert result == {"reads": 2, "value": {"weight": 2}}
    assert worker.process.poll() is not None


def test_changed_entrypoint_retires_worker(tmp_path):
    entry, checkpoint = stub(tmp_path)
    env = dict(os.environ)
    with MpnnSession(sys.executable, entry, environment=env, timeout=PATIENT) as worker:
        entry.write_text('raise RuntimeError("changed")')
        with pytest.raises(RuntimeError, match="entrypoint changed"):
            worker.execute(
                [sys.executable, str(entry), str(checkpoint)],
                tmp_path / "bad.log",
                timeout=PATIENT,
                environment=env,
            )
    assert worker.closed and worker.process.poll() is not None


def test_worker_rejects_gpu_environment_change(tmp_path):
    entry, checkpoint = stub(tmp_path)
    env = dict(os.environ)
    with (
        MpnnSession(sys.executable, entry, environment=env, timeout=PATIENT) as worker,
        pytest.raises(ValueError, match="environment changed"),
    ):
        worker.execute(
            [sys.executable, str(entry), str(checkpoint)],
            tmp_path / "bad.log",
            timeout=PATIENT,
            environment={**env, "CUDA_VISIBLE_DEVICES": "changed"},
        )
