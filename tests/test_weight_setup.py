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
