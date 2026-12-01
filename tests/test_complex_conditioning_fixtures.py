"""Frozen inputs must preserve exact structure bytes and reject corrupted priors."""

import copy
import hashlib
from pathlib import Path

import gemmi
import pytest

from tools.package_complex_conditioning_fixtures import pack, unpack


def frozen(tmp_path):
    source = gemmi.read_structure(
        str(Path(__file__).parent / "fixtures/template-target.pdb")
    )
    path = tmp_path / "source.cif"
    source.make_mmcif_document().write_file(str(path))
    fixtures = {
        "cases": [
            {
                "name": "control",
                "complex_reference": str(path),
                "framework_source": {"path": str(path), "chain": "B"},
                "job": {"target_msa": ">query\nGGGG\n"},
            }
        ]
    }
    return fixtures, path


def test_frozen_input_roundtrip_is_byte_exact_and_deduplicates_structures(tmp_path):
    fixtures, path = frozen(tmp_path)
    before = copy.deepcopy(fixtures)
    bundle = pack(fixtures, {"control": {"target_indices": [0, 2, 3]}})
    assert fixtures == before
    assert len(bundle["mmcif_by_sha256"]) == 1
    restored = unpack(bundle, tmp_path / "restored")
    case = restored["cases"][0]
    assert Path(case["complex_reference"]).read_bytes() == path.read_bytes()
    assert case["complex_reference"] == case["framework_source"]["path"]
    assert case["job"] == fixtures["cases"][0]["job"]
    assert (tmp_path / "restored/experimental-pose-references.json").is_file()


def test_corrupted_frozen_structure_fails_before_creating_output(tmp_path):
    fixtures, path = frozen(tmp_path)
    bundle = pack(fixtures)
    identity = hashlib.sha256(path.read_bytes()).hexdigest()
    bundle["mmcif_by_sha256"][identity] += "\nchanged"
    with pytest.raises(ValueError, match="checksum mismatch"):
        unpack(bundle, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
