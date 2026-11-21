import venv
from pathlib import Path

from proteinhunters import mpnn


def test_the_worker_uses_the_selected_virtual_environment(tmp_path, monkeypatch):
    environment = tmp_path / "environment"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    interpreter = environment / "bin/python"
    entrypoint = tmp_path / "run.py"
    entrypoint.write_text("")
    worker = tmp_path / "mpnn_server.py"
    worker.write_text(
        "import json,sys\n"
        'print(json.dumps({"ready": True, "prefix": sys.prefix}), flush=True)\n'
        "for line in sys.stdin: pass\n"
    )
    monkeypatch.setattr(mpnn, "__file__", str(tmp_path / "mpnn.py"))
    with mpnn.MpnnSession(interpreter, entrypoint) as session:
        assert session.python == str(interpreter)
        assert Path(session.hello["prefix"]) == environment


def test_redesign_commands_keep_the_virtual_environment_path(tmp_path, monkeypatch):
    from proteinhunters.redesign import redesign

    interpreter = tmp_path / "environment/bin/python"
    interpreter.parent.mkdir(parents=True)
    import sys

    interpreter.symlink_to(sys.executable)
    entrypoint = tmp_path / "run.py"
    entrypoint.write_text("")
    params = tmp_path / "model_params"
    params.mkdir()
    (params / "solublempnn_v_48_020.pt").write_bytes(b"checkpoint")
    pdb = tmp_path / "input.pdb"
    pdb.write_text(
        "ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )

    class Worker:
        def execute(self, command, log, **kwargs):
            assert command[0] == str(interpreter)
            from pathlib import Path

            output = Path(command[command.index("--out_folder") + 1])
            (output / "seqs").mkdir(parents=True)
            (output / "seqs/input.fa").write_text(">original\nG\n>sample\nA\n")
            Path(log).write_text("")
            return {
                "checkpoint_hashes": {
                    str(params / "solublempnn_v_48_020.pt"): "fixture"
                },
                "source_hashes": {},
                "io": {},
                "pid": 1,
            }

    sequences, _ = redesign(
        pdb,
        tmp_path / "out",
        python=interpreter,
        entrypoint=entrypoint,
        model_type="soluble_mpnn",
        seed=7,
        samples=1,
        worker=Worker(),
    )
    assert sequences == ["A"]
