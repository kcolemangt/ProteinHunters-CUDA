"""Conversion must preserve existing files and never execute a table expression."""

import hashlib
import importlib.util
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def conversion(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(
        "convert_mpnn", ROOT / "tools/convert_mpnn.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_existing_checkpoint_is_preserved_on_conflict(tmp_path, conversion):
    target, candidate = tmp_path / "weights.bin", tmp_path / "candidate"
    target.write_bytes(b"local weights")
    candidate.write_bytes(b"expected weights")
    expected = hashlib.sha256(candidate.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Existing native checkpoint differs"):
        conversion.publish(candidate, target, expected)
    assert target.read_bytes() == b"local weights"


def test_corrupt_converted_checkpoint_is_not_published(tmp_path, conversion):
    target, candidate = tmp_path / "weights.bin", tmp_path / "candidate"
    candidate.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        conversion.publish(candidate, target, "0" * 64)
    assert not target.exists()


def test_periodic_table_has_the_native_little_endian_integer_layout(
    tmp_path, conversion
):
    source = tmp_path / "model_utils.py"
    rows = [list(range(119)), [1] * 119, [2] * 119]
    source.write_text(f"self.periodic_table_features = torch.tensor({rows!r})\n")
    data = conversion.periodic_table(source)
    assert len(data) == 1428
    values = struct.unpack("<357i", data)
    assert values[:119] == tuple(range(119))
    assert values[119:238] == (1,) * 119


def test_a_nonliteral_periodic_table_is_not_evaluated(tmp_path, conversion):
    source = tmp_path / "model_utils.py"
    marker = tmp_path / "executed"
    source.write_text(
        f"self.periodic_table_features = torch.tensor(open({str(marker)!r}, 'w').write('bad'))\n"
    )
    with pytest.raises(ValueError, match="literal integer matrix"):
        conversion.periodic_table(source)
    assert not marker.exists()
