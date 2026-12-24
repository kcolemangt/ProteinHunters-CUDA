"""Search results must match the query; cached alignments are shared safely."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from proteinhunters.job_spec import build
from proteinhunters.msa import MSASearch, target_msas, validate_a3m
from proteinhunters.workflows.generate import build_parser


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
