import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "fetch_weights", Path(__file__).resolve().parents[1] / "tools/fetch_weights.py"
)
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)


def downloads(monkeypatch, payload=b"checkpoint", expected=None):
    expected = expected or hashlib.sha256(payload).hexdigest()
    record = {
        "path": "test/weights.bin.zst",
        "size": len(payload),
        "lfs": {"oid": expected},
    }

    def open_url(url, **kwargs):
        return io.BytesIO(json.dumps([record]).encode() if "/api/" in url else payload)

    monkeypatch.setattr(weights.urllib.request, "urlopen", open_url)
    return expected


def test_download_and_repeat_verify_the_content_and_marker(tmp_path, monkeypatch):
    expected = downloads(monkeypatch)
    path = weights.fetch(tmp_path, "test", "test/weights.bin.zst", "1" * 40)
    assert weights.digest(path) == expected
    assert (
        path.with_name(".source").read_text()
        == weights.BASE + "1" * 40 + "/test/weights.bin.zst"
    )
    assert weights.fetch(tmp_path, "test", "test/weights.bin.zst", "1" * 40) == path


def test_a_conflicting_local_weight_is_never_replaced(tmp_path, monkeypatch):
    downloads(monkeypatch)
    path = tmp_path / "af3am-test/weights.bin.zst"
    path.parent.mkdir()
    path.write_bytes(b"local data")
    with pytest.raises(ValueError, match="refusing to replace"):
        weights.fetch(tmp_path, "test", "test/weights.bin.zst", "1" * 40)
    assert path.read_bytes() == b"local data"
    assert not path.with_name(".source").exists()


def test_corrupt_download_is_not_published(tmp_path, monkeypatch):
    downloads(monkeypatch, expected="0" * 64)
    with pytest.raises(ValueError, match="verification"):
        weights.fetch(tmp_path, "test", "test/weights.bin.zst", "1" * 40)
    assert not list((tmp_path / "af3am-test").iterdir())


def test_every_model_and_dependency_has_licence_metadata():
    from proteinhunters.model_catalog import (
        DEPENDENCIES,
        DEPENDENCY_LICENCES,
        LICENCES,
        MODELS,
    )

    assert set(LICENCES) == set(MODELS)
    for model, (licence, url) in LICENCES.items():
        assert isinstance(licence, str) and licence, f"Missing licence for {model}"
        assert isinstance(url, str) and url.startswith("https://"), (
            f"Missing URL for {model}"
        )

    referenced_deps = {dep[0] for deps in DEPENDENCIES.values() for dep in deps}
    assert referenced_deps <= set(DEPENDENCY_LICENCES)
    for dep in referenced_deps:
        licence, url = DEPENDENCY_LICENCES[dep]
        assert isinstance(licence, str) and licence, f"Missing licence for {dep}"
        assert isinstance(url, str) and url.startswith("https://"), (
            f"Missing URL for {dep}"
        )


def test_fetch_weights_prints_licence_pointers(capsys):
    weights.print_licence_notice("esmfold2")
    out = capsys.readouterr().out
    assert "Model esmfold2: MIT" in out
    assert "https://huggingface.co/biohub/ESMFold2" in out
    assert "Dependency esmc: MIT" in out
    assert "https://huggingface.co/biohub/ESMC-6B" in out
