"""Search results must match the query; cached alignments are shared safely."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from proteinhunters.job_spec import build
from proteinhunters.msa import MSASearch, target_msas, validate_a3m
from proteinhunters.msa import main as msa_main
from proteinhunters.workflows import generate
from proteinhunters.workflows.generate import build_parser, validate_msa_options


def client(tmp_path, monkeypatch, **kwargs):
    calls = []
    search = MSASearch(None, cache=tmp_path / "cache", **kwargs)

    def provider(sequence, output):
        calls.append(sequence)
        time.sleep(0.02)
        output.mkdir(parents=True)
        return f">query\n{sequence}\n>hit\n{sequence}\n", {"search_seconds": 0.02}

    monkeypatch.setattr(search, "_search", provider)
    return search, calls


def test_generation_defaults_to_target_msa_search():
    parser = build_parser()
    arguments = ["--model", "boltz2", "--output", "output"]
    assert parser.parse_args(arguments).msa_mode == "auto"
    assert parser.parse_args([*arguments, "--msa-mode", "single"]).msa_mode == "single"


def test_cache_hit_needs_no_native_binary_or_network(tmp_path, monkeypatch):
    search, calls = client(tmp_path, monkeypatch)
    first, record = search.fetch("ACDE", tmp_path / "first")
    offline = MSASearch(None, cache=tmp_path / "cache")
    second, hit = offline.fetch("ACDE", tmp_path / "second")
    assert first == second and not record["cache_hit"] and hit["cache_hit"]
    assert calls == ["ACDE"]
    assert not (tmp_path / "second").exists()


def test_concurrent_requests_search_once(tmp_path, monkeypatch):
    search, calls = client(tmp_path, monkeypatch)
    with ThreadPoolExecutor(3) as pool:
        results = list(
            pool.map(
                lambda index: search.fetch("ACDE", tmp_path / str(index)), range(3)
            )
        )
    assert calls == ["ACDE"]
    assert sum(record["cache_hit"] for _, record in results) == 2


def test_corrupt_query_is_refetched_even_with_a_matching_payload_checksum(
    tmp_path, monkeypatch
):
    search, calls = client(tmp_path, monkeypatch)
    search.fetch("ACDE", tmp_path / "first")
    path = next((tmp_path / "cache").rglob("*.json"))
    entry = json.loads(path.read_text())
    entry["a3m"] = ">wrong\nFGHI\n"
    entry["sha256"] = hashlib.sha256(entry["a3m"].encode()).hexdigest()
    path.write_text(json.dumps(entry))
    _, record = search.fetch("ACDE", tmp_path / "second")
    assert record["cache_replaced_invalid"] and calls == ["ACDE", "ACDE"]


def test_provider_and_database_identity_separate_cache_entries(tmp_path, monkeypatch):
    a, first = client(tmp_path, monkeypatch, server="https://one.example")
    b, second = client(tmp_path, monkeypatch, server="https://two.example")
    c, third = client(
        tmp_path, monkeypatch, server="https://one.example", database_id="other-db"
    )
    for index, search in enumerate((a, b, c)):
        search.fetch("ACDE", tmp_path / str(index))
    assert first == second == third == ["ACDE"]
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 3


def test_auto_alignment_preserves_input_and_never_searches_binder(
    tmp_path, monkeypatch
):
    search, calls = client(tmp_path, monkeypatch)
    job = build(binder_length=3, targets=["ACDE", "ACDE"])
    updated, records = target_msas(job, search, tmp_path / "msa")
    assert calls == ["ACDE"]
    assert not updated["sequences"][0]["protein"]["unpairedMsa"]
    assert not job["sequences"][1]["protein"]["unpairedMsa"]
    assert records[1]["cache_hit"]
    repeated, supplied = target_msas(updated, search, tmp_path / "provided")
    assert repeated == updated and all(row["source"] == "provided" for row in supplied)
    assert calls == ["ACDE"]


def test_auto_alignment_preserves_a_supplied_target_alignment_path(
    tmp_path, monkeypatch
):
    search, calls = client(tmp_path, monkeypatch)
    job = build(binder_length=3, targets=["ACDE"])
    job["sequences"][1]["protein"]["unpairedMsaPath"] = "target.a3m"
    updated, records = target_msas(job, search, tmp_path / "msa")
    assert updated == job
    assert records == [{"chain": "B", "source": "provided", "path": "target.a3m"}]
    assert calls == []


@pytest.mark.parametrize(
    "text",
    ["ACDE\n", ">q\nFGHI\n", ">q\nACDE\n>short\nACD\n", ">q\nACDE\n>bad\nA?DE\n"],
)
def test_malformed_or_wrong_query_alignments_fail(text):
    with pytest.raises(ValueError, match=r"A3M|alignment"):
        validate_a3m(text, "ACDE")


def test_native_multicall_symlink_name_is_preserved(tmp_path):
    native = tmp_path / "featurise"
    native.write_text(
        f"#!{sys.executable}\n"
        "import json,sys\nfrom pathlib import Path\n"
        "assert Path(sys.argv[0]).name == 'msa-search'\n"
        "q=next(arg.split('=',1)[1] for arg in sys.argv if arg.startswith('--sequence='))\n"
        "Path(sys.argv[1]).write_text(json.dumps({'sequences':[{'protein':{'sequence':q,'unpairedMsa':'>q\\n'+q+'\\n'}}]}))\n"
    )
    native.chmod(0o755)
    link = tmp_path / "msa-search"
    link.symlink_to(native)
    text, record = MSASearch(link, cache=tmp_path / "cache").fetch(
        "ACDE", tmp_path / "run"
    )
    assert validate_a3m(text, "ACDE") == 1 and not record["cache_hit"]


def test_failed_refresh_preserves_the_last_valid_shared_entry(tmp_path, monkeypatch):
    search, calls = client(tmp_path, monkeypatch)
    original, _ = search.fetch("ACDE", tmp_path / "first")
    search.refresh = True

    def unavailable(*args):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(search, "_search", unavailable)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        search.fetch("ACDE", tmp_path / "failed")
    offline = MSASearch(None, cache=tmp_path / "cache")
    cached, record = offline.fetch("ACDE", tmp_path / "offline")
    assert cached == original and record["cache_hit"] and calls == ["ACDE"]


def test_refresh_bypasses_valid_cache_and_validates_replacement(tmp_path, monkeypatch):
    search, calls = client(tmp_path, monkeypatch)
    search.fetch("ACDE", tmp_path / "first")
    search.refresh = True
    _, record = search.fetch("ACDE", tmp_path / "refresh")
    assert not record["cache_hit"] and calls == ["ACDE", "ACDE"]


def _fake_msa_binary(tmp_path, *, mode="ok"):
    binary = tmp_path / f"msa-search-{mode}"
    if mode == "fail":
        body = "import sys; sys.exit(7)\n"
    elif mode == "timeout":
        body = "import time; time.sleep(5)\n"
    else:
        body = (
            "import json, sys\nfrom pathlib import Path\n"
            "q = next(a.split('=', 1)[1] for a in sys.argv if a.startswith('--sequence='))\n"
            "Path(sys.argv[1]).write_text(json.dumps({'sequences': [{'protein': {'sequence': q, 'unpairedMsa': '>q\\n' + q + '\\n'}}]}))\n"
        )
    binary.write_text(f"#!{sys.executable}\n{body}")
    binary.chmod(0o755)
    return binary


def _hallucination_argv(output, *extra):
    return [
        "--workflow",
        "hallucination",
        "--model",
        "boltz2",
        "--target-seq",
        "ACDEFGHIK",
        "--binder-length",
        "12",
        "--binary",
        "b",
        "--weights-root",
        "w",
        "--featurizer",
        "f",
        "--gradient-binary",
        "g",
        "--mpnn-python",
        "p",
        "--mpnn-entrypoint",
        "e",
        "--output",
        str(output),
        *extra,
    ]


def test_allow_remote_false_hits_valid_cache_without_subprocess_or_notice(
    tmp_path, monkeypatch, capsys
):
    search, calls = client(tmp_path, monkeypatch)
    expected, _ = search.fetch("MKTWSECRETSEQ", tmp_path / "seed")
    assert calls == ["MKTWSECRETSEQ"]

    offline = MSASearch(None, cache=tmp_path / "cache", allow_remote=False)
    monkeypatch.setattr(
        offline, "_search", lambda *a, **kw: pytest.fail("must not invoke _search")
    )
    a3m, record = offline.fetch("MKTWSECRETSEQ", tmp_path / "hit")
    assert a3m == expected and record["cache_hit"] is True
    assert not (tmp_path / "hit").exists()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("mode", ["miss", "corrupt", "null_a3m", "refresh", "no_cache"])
def test_allow_remote_false_fails_closed_before_subprocess_without_leaking_sequence(
    tmp_path, monkeypatch, mode
):
    secret = "MKTWSECRETANTIGEN"
    if mode in ("corrupt", "null_a3m", "refresh"):
        seed, _ = client(tmp_path, monkeypatch)
        seed.fetch(secret, tmp_path / "seed")
    if mode in ("corrupt", "null_a3m"):
        path = next((tmp_path / "cache").rglob("*.json"))
        entry = json.loads(path.read_text())
        if mode == "null_a3m":
            entry["a3m"] = None
        else:
            entry["a3m"] = ">bad\nAAAA\n"
            entry["sha256"] = hashlib.sha256(entry["a3m"].encode()).hexdigest()
        path.write_text(json.dumps(entry))

    offline = MSASearch(
        None,
        cache=None if mode == "no_cache" else tmp_path / "cache",
        refresh=(mode == "refresh"),
        allow_remote=False,
    )
    monkeypatch.setattr(
        offline, "_search", lambda *a, **kw: pytest.fail("must not invoke _search")
    )
    with pytest.raises(RuntimeError, match="cache_key=") as exc:
        offline.fetch(secret, tmp_path / "blocked")
    msg = str(exc.value)
    assert secret not in msg and "--msa-mode single" in msg
    assert not (tmp_path / "blocked").exists()


def test_remote_search_notice_redacts_sequence_and_skips_preflight_errors(
    tmp_path, capsys
):
    secret = "MKTWPRIVATEANTIGEN"
    binary = _fake_msa_binary(tmp_path)
    server = "https://msa.example.org"
    search = MSASearch(binary, cache=tmp_path / "cache", server=server)

    # Pre-existing output directory fails before logging an upload notice
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        search.fetch(secret, existing)
    assert capsys.readouterr().err == ""

    a3m, first = search.fetch(secret, tmp_path / "first")
    err_first = capsys.readouterr().err
    assert not first["cache_hit"] and validate_a3m(a3m, secret) == 1
    assert server in err_first and f"{len(secret)} aa" in err_first
    assert "PROTEINHUNTERS_OFFLINE=1" in err_first and "--msa-mode single" in err_first
    assert secret not in err_first

    _, second = search.fetch(secret, tmp_path / "second")
    assert second["cache_hit"] is True and capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("mode", "timeout", "match"),
    [("fail", 30, "exit code 7"), ("timeout", 0.05, "timed out")],
)
def test_remote_search_subprocess_errors_do_not_leak_sequence(
    tmp_path, mode, timeout, match
):
    secret = "MKTWPRIVATEANTIGEN"
    binary = _fake_msa_binary(tmp_path, mode=mode)
    search = MSASearch(binary, cache=tmp_path / "cache", timeout=timeout)
    with pytest.raises(RuntimeError, match=match) as exc:
        search.fetch(secret, tmp_path / mode)
    assert secret not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__ is True


@pytest.mark.parametrize(
    ("env", "extra_args", "match"),
    [
        ({}, ["--offline", "--msa-mode", "search"], "cannot be combined"),
        (
            {"PROTEINHUNTERS_OFFLINE": "1"},
            ["--msa-mode", "search"],
            "cannot be combined",
        ),
        (
            {"PROTEINHUNTERS_OFFLINE": "true"},
            ["--msa-mode", "search"],
            "cannot be combined",
        ),
        ({}, ["--msa-mode", "cache-only", "--msa-refresh"], "cannot be combined"),
        ({}, ["--offline", "--msa-refresh"], "cannot be combined"),
    ],
)
def test_cli_rejects_incompatible_offline_and_msa_flags(
    tmp_path, monkeypatch, capsys, env, extra_args, match
):
    monkeypatch.delenv("PROTEINHUNTERS_OFFLINE", raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    args = build_parser().parse_args(
        ["--model", "boltz2", "--output", str(tmp_path / "out"), *extra_args]
    )
    with pytest.raises(ValueError, match=match):
        validate_msa_options(args)

    with pytest.raises(SystemExit) as stop:
        generate.main(_hallucination_argv(tmp_path / "cli_out", *extra_args))
    assert stop.value.code == 2
    assert match in capsys.readouterr().err
    assert not (tmp_path / "cli_out").exists()


def test_standalone_msa_cli_honors_offline_env_and_cache_only(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("PROTEINHUNTERS_OFFLINE", raising=False)
    base = ["--model", "boltz2", "--output", "out"]
    assert build_parser().parse_args(base).offline is False
    assert (
        build_parser().parse_args([*base, "--msa-mode", "cache-only"]).msa_mode
        == "cache-only"
    )
    monkeypatch.setenv("PROTEINHUNTERS_OFFLINE", "YES")
    assert build_parser().parse_args(base).offline is True
    monkeypatch.setenv("PROTEINHUNTERS_OFFLINE", "0")
    assert build_parser().parse_args(base).offline is False

    # PROTEINHUNTERS_OFFLINE=1 alone blocks standalone msa.py dispatch and rejects --refresh
    monkeypatch.setenv("PROTEINHUNTERS_OFFLINE", "1")
    dispatched = []
    monkeypatch.setattr(MSASearch, "_search", lambda *a, **kw: dispatched.append(a))
    with pytest.raises(RuntimeError, match="cache_key="):
        msa_main(
            [
                "--sequence",
                "ACDE",
                "--binary",
                str(tmp_path / "missing"),
                "--output",
                str(tmp_path / "env-miss"),
                "--cache",
                str(tmp_path / "cache"),
            ]
        )
    assert dispatched == []
    with pytest.raises(SystemExit):
        msa_main(
            [
                "--sequence",
                "ACDE",
                "--binary",
                str(tmp_path / "missing"),
                "--output",
                str(tmp_path / "env-refresh"),
                "--refresh",
            ]
        )

    # Populated cache still hits cleanly under --cache-only
    monkeypatch.delenv("PROTEINHUNTERS_OFFLINE", raising=False)
    monkeypatch.undo()
    binary = _fake_msa_binary(tmp_path)
    MSASearch(binary, cache=tmp_path / "cache").fetch("ACDE", tmp_path / "seed")
    capsys.readouterr()
    msa_main(
        [
            "--sequence",
            "ACDE",
            "--binary",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "cli-hit"),
            "--cache",
            str(tmp_path / "cache"),
            "--cache-only",
        ]
    )
    assert json.loads(capsys.readouterr().out)["provenance"]["cache_hit"] is True


@pytest.mark.parametrize(
    ("env", "extra_args", "expected_allow_remote"),
    [
        ({}, [], True),
        ({}, ["--msa-mode", "cache-only"], False),
        ({}, ["--offline"], False),
        ({"PROTEINHUNTERS_OFFLINE": "1"}, [], False),
    ],
)
def test_generate_main_passes_allow_remote_to_msa_search(
    tmp_path, monkeypatch, env, extra_args, expected_allow_remote
):
    import subprocess

    monkeypatch.delenv("PROTEINHUNTERS_OFFLINE", raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    seen = {}

    class StopAfterMsaInit(Exception):
        pass

    def fake_msa_search(*args, **kwargs):
        seen.update(kwargs)
        raise StopAfterMsaInit

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "GPU-fixture")
    monkeypatch.setattr("proteinhunters.msa.MSASearch", fake_msa_search)
    with pytest.raises(StopAfterMsaInit):
        generate.main(_hallucination_argv(tmp_path / "run", *extra_args))
    assert seen["allow_remote"] is expected_allow_remote
