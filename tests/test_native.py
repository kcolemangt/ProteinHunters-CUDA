import json
import os
import subprocess
import sys

import pytest
from budgets import PATIENT

from proteinhunters.native import NativeSession


def session(tmp_path, mode="valid"):
    binary = tmp_path / "native-stub"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import sys,time,json
from pathlib import Path
args=dict(x[2:].split('=',1) for x in sys.argv[1:])
if 'serve' in args:
 print('native: serving '+args['serve'],flush=True)
 while True:time.sleep(.1)
out=Path(args['out']);out.write_text('data_native\\n')
"""
        + ("raise SystemExit(3)\n" if mode == "exit" else "")
        + (
            "raise SystemExit(0)\n"
            if mode == "missing"
            else """
stem=out.with_suffix('')
Path(str(stem)+'_confidences.json').write_text(json.dumps({'serialization':'roundtrip-v1','token_chain_ids':['A','B'],'pae':[[0,2],[3,0]]}))
Path(str(stem)+'_summary_confidences.json').write_text(json.dumps({'ptm':.7,'iptm':.6,'ranking_score':.65,'mean_plddt':80}))
"""
        )
    )
    binary.chmod(0o755)
    weight = tmp_path / "weights/af3am-boltz2/boltz2.int8.bin.zst"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"test weights")
    from proteinhunters.model_catalog import BASE, MODELS

    _, remote, revision = MODELS["boltz2"]
    (weight.parent / ".source").write_text(BASE + revision + "/" + remote)
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "AAA",
                            "unpairedMsa": ">query\nAAA\n",
                            "templates": [],
                        }
                    },
                    {"protein": {"id": "B", "sequence": "DDD", "templates": []}},
                ],
                "modelSeeds": [7],
            }
        )
    )
    return NativeSession(binary, weight.parent.parent, "boltz2", timeout=PATIENT), job


def predict(worker, job, output):
    return worker.predict(job, output, seed=7, recycles=3, steps=200, samples=1)


def test_resident_reuse_preserves_input_and_records_settings(tmp_path):
    worker, job = session(tmp_path)
    with worker:
        pid = worker.process.pid
        result = predict(worker, job, tmp_path / "one")
        predict(worker, job, tmp_path / "two")
        assert worker.process.pid == pid and worker.process.poll() is None
        assert (tmp_path / "one/prediction_input.json").read_bytes() == job.read_bytes()
        assert result["provenance"]["steps"] == 200
        assert result["confidence"]["pae"][1][0] == 3
        assert result["summary"]["iptm"] == 0.6
    assert worker.process.poll() is not None
    assert not worker.root.exists()


@pytest.mark.parametrize("mode", ["exit", "missing"])
def test_incomplete_prediction_fails_and_retires_worker(tmp_path, mode):
    worker, job = session(tmp_path, mode)
    expected = subprocess.CalledProcessError if mode == "exit" else FileNotFoundError
    with worker, pytest.raises(expected):
        predict(worker, job, tmp_path / "result")
    status = json.loads((tmp_path / "result/native.json").read_text())
    assert status["status"] == "failed"
    assert worker.process.poll() is not None


def test_existing_results_never_overwritten(tmp_path):
    worker, job = session(tmp_path)
    output = tmp_path / "result"
    output.mkdir()
    (output / "sentinel").write_text("preserved")
    with pytest.raises(FileExistsError):
        predict(worker, job, output)
    assert worker.process is None
    assert (output / "sentinel").read_text() == "preserved"


def test_native_chain_count_cannot_drop_a_requested_target(tmp_path):
    worker, job = session(tmp_path)
    document = json.loads(job.read_text())
    document["sequences"].append({"protein": {"id": "C", "sequence": "EEE"}})
    job.write_text(json.dumps(document))
    with worker, pytest.raises(ValueError, match="chain count"):
        predict(worker, job, tmp_path / "missing-target")
    assert worker.closed


def test_independent_target_label_is_restored_in_structure_and_confidences(tmp_path):
    import gemmi

    from proteinhunters.native import restore_chain_ids

    structure = gemmi.Structure()
    structure.add_model(gemmi.Model("1"))
    for label in ("A", "B"):
        chain = gemmi.Chain(label)
        residue = gemmi.Residue()
        residue.name = "ALA"
        residue.seqid = gemmi.SeqId(1, " ")
        atom = gemmi.Atom()
        atom.name = "CA"
        atom.pos = gemmi.Position(1, 2, 3)
        residue.add_atom(atom)
        chain.add_residue(residue)
        structure[0].add_chain(chain)
    path = tmp_path / "native.cif"
    structure.make_mmcif_document().write_file(str(path))
    full = {
        "token_chain_ids": ["A", "B"],
        "atom_chain_ids": ["A", "B"],
        "pae": [[0, 2], [3, 0]],
    }
    summary = {"chain_ids": ["A", "B"]}
    job = {"sequences": [{"protein": {"id": "A"}}, {"protein": {"id": "C"}}]}
    restored, mapping = restore_chain_ids(job, path, full, summary)
    assert mapping == {"A": "A", "B": "C"}
    assert (
        full["token_chain_ids"]
        == full["atom_chain_ids"]
        == summary["chain_ids"]
        == ["A", "C"]
    )
    assert full["pae"] == [[0, 2], [3, 0]]
    assert [chain.name for chain in gemmi.read_structure(str(restored))[0]] == [
        "A",
        "C",
    ]
    assert (
        gemmi.read_structure(str(restored))[0]["C"][0][0].pos.dist(
            gemmi.Position(1, 2, 3)
        )
        == 0
    )


def test_core_import_does_not_load_model_frameworks():
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import proteinhunters.native; "
                'assert not ({"jax", "torch", "haiku", "alphafold3"} & set(sys.modules))'
            ),
        ],
        env=os.environ,
        check=True,
    )


def test_unpatched_confidence_rejected(tmp_path):
    from proteinhunters.native import confidence

    stem = tmp_path / "model"
    (tmp_path / "model_confidences.json").write_text("{}")
    (tmp_path / "model_summary_confidences.json").write_text("{}")
    with pytest.raises(ValueError, match="precision patch"):
        confidence(stem)


def test_soft_input_is_explicit_per_job_and_hashed(tmp_path):
    worker, job = session(tmp_path)
    payload = {"probabilities": [[0.05] * 20] * 3, "mask": [True] * 3}
    with worker:
        soft = worker.predict(
            job,
            tmp_path / "soft",
            seed=7,
            recycles=3,
            steps=200,
            samples=1,
            soft_input=payload,
        )
        plain = predict(worker, job, tmp_path / "plain")
    assert soft["provenance"]["soft_input_sha256"]
    assert any(arg.startswith("--soft-sequence=") for arg in soft["provenance"]["argv"])
    assert plain["provenance"]["soft_input_sha256"] is None
    assert not any(
        arg.startswith("--soft-sequence=") for arg in plain["provenance"]["argv"]
    )
    assert not (tmp_path / "plain/soft_sequence.txt").exists()


def test_memory_input_matches_file_input(tmp_path):
    worker, job = session(tmp_path)
    raw = job.read_bytes()
    with worker:
        disk = predict(worker, job, tmp_path / "disk")
        job.unlink()
        memory = predict(worker, raw, tmp_path / "memory")
    assert (tmp_path / "memory/prediction_input.json").read_bytes() == raw
    assert memory["provenance"]["input_sha256"] == disk["provenance"]["input_sha256"]
    assert memory["confidence"] == disk["confidence"]
    assert memory["summary"] == disk["summary"]


def test_alphafold3_identity_is_preserved_while_native_name_is_af3(tmp_path):
    old, job = session(tmp_path)
    weight = old.weights_root / "af3am-af3/af3.int8.bin.zst"
    weight.parent.mkdir()
    weight.write_bytes(b"AF3 fixture weights")
    worker = NativeSession(old.binary, old.weights_root, "alphafold3", timeout=PATIENT)
    with worker:
        assert "--model=af3" in worker.process.args
        result = predict(worker, job, tmp_path / "af3")
    assert result["provenance"]["model"] == "alphafold3"
    assert result["provenance"]["native_model"] == "af3"
    assert "--model=af3" in result["provenance"]["argv"]
    assert "af3am-af3/af3.int8.bin.zst" in result["provenance"]["weights"]


def test_provenance_covers_existing_decompressed_weights(tmp_path):
    old, _ = session(tmp_path)
    raw = old.weights_root / "af3am-boltz2/boltz2.int8.bin.zst.raw"
    raw.mkdir()
    (raw / "weights.bin").write_bytes(b"actual native cache")
    from proteinhunters.native import sha256

    worker = NativeSession(old.binary, old.weights_root, "boltz2", timeout=PATIENT)
    assert worker.identity["weight_files_sha256"][
        "boltz2.int8.bin.zst.raw/weights.bin"
    ] == sha256(raw / "weights.bin")


def test_chai_dependency_is_checked_and_recorded_before_startup(tmp_path):
    original, _ = session(tmp_path)
    from proteinhunters.model_catalog import BASE, MODELS

    native, remote, revision = MODELS["chai1"]
    directory = original.weights_root / ("af3am-" + native)
    directory.mkdir()
    (directory / remote.rsplit("/", 1)[1]).write_bytes(b"chai fixture")
    (directory / ".source").write_text(BASE + revision + "/" + remote)
    with pytest.raises(FileNotFoundError, match="esm2"):
        NativeSession(original.binary, original.weights_root, "chai1")
    lm = original.weights_root / "af3am-esm2"
    lm.mkdir()
    (lm / "esm2.bin.zst").write_bytes(b"language model fixture")
    cache = lm / "esm2.bin.zst.raw"
    cache.mkdir()
    (cache / "tensor").write_bytes(b"actual tensor fixture")
    with NativeSession(original.binary, original.weights_root, "chai1") as worker:
        dependency = worker.identity["dependencies"][0]
        assert dependency["name"] == "esm2"
        assert set(dependency["weight_files_sha256"]) == {
            "esm2.bin.zst",
            "esm2.bin.zst.raw/tensor",
        }


def test_esmfold_maps_recycles_to_passes_and_preserves_missing_ranking(
    tmp_path, monkeypatch
):
    original, job = session(tmp_path)
    from proteinhunters.model_catalog import BASE, EF2_REVISION

    folder = original.weights_root / "af3am-esmfold2"
    folder.mkdir()
    (folder / "esmfold2.bin.zst").write_bytes(b"fold fixture")
    (folder / "esmfold2.lm.npz").write_bytes(b"shim fixture")
    (folder / ".source").write_text(BASE + EF2_REVISION + "/esmfold2/esmfold2.bin.zst")
    lm = original.weights_root / "af3am-esmc"
    lm.mkdir()
    (lm / "esmc.bin.zst").write_bytes(b"lm fixture")
    (lm / ".source").write_text(BASE + EF2_REVISION + "/lm/esmc.bin.zst")
    binary = original.binary
    binary.write_text(binary.read_text().replace("'ranking_score':.65,", ""))
    with NativeSession(
        binary, original.weights_root, "esmfold2", timeout=PATIENT
    ) as worker:
        monkeypatch.setattr(
            worker,
            "_ef2_request",
            lambda command, output, log, record: subprocess.run(
                command, stdout=log, check=True
            ),
        )
        result = predict(worker, job, tmp_path / "ef2-result")
        assert result["structure"].suffix == ".pdb"
        assert "ranking_score" not in result["summary"]
        argv = result["provenance"]["argv"]
        assert "--passes=4" in argv and "--model=ef2" in argv
        assert not any(a.startswith(("--recycles=", "--samples=")) for a in argv)
        assert "esmfold2.lm.npz" in worker.identity["weight_files_sha256"]
        with pytest.raises(ValueError, match="one sample"):
            worker.predict(
                job, tmp_path / "invalid", seed=7, recycles=3, steps=200, samples=2
            )
        assert not (tmp_path / "invalid").exists()


def test_ef2_alignment_bridge_preserves_msa_and_chain_copies():
    from proteinhunters.native import ef2_alignments

    msa = ">query\nAAA\n>homolog\nAaAA\n"
    job = {
        "sequences": [
            {"protein": {"id": ["A", "B"], "sequence": "AAA", "unpairedMsa": msa}},
            {"protein": {"id": "C", "sequence": "DDD"}},
        ]
    }
    assert ef2_alignments(job) == [msa, msa, ">query\nDDD\n"]
    protein = job["sequences"][0]["protein"]
    for key, value in [
        ("pairedMsa", msa),
        ("templates", [{"mmcif": "x"}]),
        ("unpairedMsaPath", "/missing"),
    ]:
        protein[key] = value
        with pytest.raises(
            ValueError,
            match=r"ESMFold2 does not support templates|ESMFold2 paired MSA integration is unavailable|ESMFold2 requires inline unpairedMsa, not an external MSA path",
        ):
            ef2_alignments(job)
        del protein[key]


@pytest.mark.parametrize("exit_code", [0, 3])
def test_ef2_queue_protocol_without_gpu(tmp_path, exit_code):
    import threading
    import time

    worker, _ = session(tmp_path)
    worker.is_ef2 = True
    worker.fold_weights = tmp_path
    feature = worker.binary.parent / "cpp/featurise/ef2-featurise"
    feature.parent.mkdir(parents=True)
    feature.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nimport sys\nPath(sys.argv[1]).mkdir()\n"
    )
    feature.chmod(0o755)
    seen = []

    def serve():
        # How long this stand-in server waits for the request, not how long the
        # request may take. Three seconds was enough idle and not under load:
        # if the main thread is slow to write the job, the server gives up, no
        # .done ever appears, and the test fails for want of a server rather
        # than for anything it is testing. It returns as soon as it is served.
        deadline = time.monotonic() + PATIENT
        while time.monotonic() < deadline:
            jobs = list(worker.server.glob("*.job"))
            if jobs:
                request = jobs[0]
                seen.extend(request.read_text().splitlines())
                request.with_suffix(".log").write_text("native evidence\n")

                tmp = request.with_suffix(".done.tmp")
                tmp.write_text(str(exit_code))
                tmp.rename(request.with_suffix(".done"))
                request.unlink()
                return
            time.sleep(0.01)

    with worker:
        assert worker.server.is_dir()
        thread = threading.Thread(target=serve)
        thread.start()
        record = {}
        with (tmp_path / "request.log").open("w") as log:
            command = [
                str(worker.binary),
                "--job=job.json",
                "--passes=4",
                "--seed=7",
                "--out=result.pdb",
            ]
            if exit_code:
                with pytest.raises(RuntimeError, match="exit code 3"):
                    worker._ef2_request(command, tmp_path, log, record)
            else:
                worker._ef2_request(command, tmp_path, log, record)
        thread.join(timeout=PATIENT)
        assert "--passes=4" in seen and "--seed=7" in seen
        assert not any(s.startswith("--job=") for s in seen)
        assert not os.path.exists(seen[0])
        assert (tmp_path / "request.log").read_text() == "native evidence\n"
        assert record["featurizer_sha256"]


def test_bare_lowercase_nan_is_parsed_and_named(tmp_path):
    """A protein-only model handed a nucleic complex returns an all-NaN PAE, and the C
    writer prints bare `nan`, which is not JSON. A strict parse died with a byte offset
    that said nothing; the fault must be named instead."""
    import json

    import pytest

    from proteinhunters.native import confidence

    stem = tmp_path / "model"
    (tmp_path / "model_confidences.json").write_text(
        '{"serialization": "roundtrip-v1", "pae": [[nan,nan],[nan,nan]], '
        '"token_chain_ids": ["A","B"], "atom_plddts": [nan], "atom_chain_ids": ["A"]}'
    )
    (tmp_path / "model_summary_confidences.json").write_text(
        json.dumps({"ptm": 0.5, "mean_plddt": 50.0, "ranking_score": 1.0, "iptm": 0.5})
    )
    with pytest.raises(ValueError, match="non-finite"):
        confidence(stem)


def test_a_normal_confidences_file_still_parses(tmp_path):
    import json

    from proteinhunters.native import confidence

    stem = tmp_path / "model"
    (tmp_path / "model_confidences.json").write_text(
        json.dumps(
            {
                "serialization": "roundtrip-v1",
                "pae": [[0.5, 1.0], [1.0, 0.5]],
                "token_chain_ids": ["A", "B"],
                "atom_plddts": [90.0],
                "atom_chain_ids": ["A"],
            }
        )
    )
    (tmp_path / "model_summary_confidences.json").write_text(
        json.dumps({"ptm": 0.5, "mean_plddt": 50.0, "ranking_score": 1.0, "iptm": 0.5})
    )
    full, summary = confidence(stem)
    assert full["pae"][0][1] == 1.0 and summary["iptm"] == 0.5


def test_job_bytes_reads_the_gzipped_export(tmp_path):
    """The dedup pass gzips cycle exports; every reader must still find them."""
    import gzip

    from proteinhunters.native import job_bytes

    payload = b'{"sequences": []}'
    with gzip.open(tmp_path / "prediction_input.json.gz", "wb") as handle:
        handle.write(payload)
    assert job_bytes(tmp_path / "prediction_input.json") == payload


def test_job_bytes_prefers_the_plain_file(tmp_path):
    import gzip

    from proteinhunters.native import job_bytes

    plain = tmp_path / "job.json"
    plain.write_bytes(b"plain")
    with gzip.open(tmp_path / "job.json.gz", "wb") as handle:
        handle.write(b"packed")
    assert job_bytes(plain) == b"plain"


def test_job_bytes_passes_bytes_through():
    from proteinhunters.native import job_bytes

    assert job_bytes(b'{"a": 1}') == b'{"a": 1}'


def test_job_bytes_raises_for_the_asked_for_path(tmp_path):
    from proteinhunters.native import job_bytes

    with pytest.raises(FileNotFoundError) as caught:
        job_bytes(tmp_path / "absent.json")
    assert "absent.json" in str(caught.value)


def test_server_exit_carries_the_server_log(tmp_path):
    "A dead resident server must say WHY, not just that it died."
    worker, job = session(tmp_path)
    with worker.start():
        assert "serving" in worker.server_tail()
        worker.process.kill()
        worker.process.wait()
        with pytest.raises(RuntimeError) as error:
            worker.start()
    assert "serving" in str(error.value) and "exit" in str(error.value)


def test_server_tail_survives_a_missing_log(tmp_path):
    worker, _ = session(tmp_path)
    worker.log_path = tmp_path / "nope.log"

    class _Sink:
        def flush(self):
            raise OSError("closed")

    worker.log = _Sink()
    assert "unreadable" in worker.server_tail()


def test_job_tail_reports_a_served_folds_last_words():
    import pathlib
    import tempfile

    from proteinhunters.native import job_tail

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "x.log"
        p.write_text("warming up\nout of memory folding 279 tokens\n")
        assert "out of memory" in job_tail(p)
        assert "no job log" in job_tail(pathlib.Path(d) / "missing.log")
        p.write_text("")
        assert "empty" in job_tail(p)
