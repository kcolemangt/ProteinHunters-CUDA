import sys
import types

import pytest

from proteinhunters.mpnn_output import backbone_output_policy


def test_only_disposable_backbones_are_suppressed_and_proxy_restores(
    tmp_path, monkeypatch
):
    calls = []
    module = types.ModuleType("prody")
    module.writePDB = lambda path, *a, **k: calls.append(str(path)) or str(path)
    monkeypatch.setitem(sys.modules, "prody", module)
    command = ["python", "run.py", "--out_folder", str(tmp_path)]
    backbone = tmp_path / "backbones/input_1.pdb"
    packed = tmp_path / "packed/input_1.pdb"
    with pytest.raises(RuntimeError, match="upstream"):
        with backbone_output_policy(command, skip=True) as stats:
            from prody import writePDB

            assert writePDB(backbone, None) == str(backbone)
            writePDB(packed, None)
            writePDB(tmp_path / "backbones/nested/keep.pdb", None)
            writePDB(tmp_path / "backbones/keep.cif", None)
            assert stats["suppressed_backbone_writes"] == 1
            raise RuntimeError("upstream failure")
    assert sys.modules["prody"] is module
    assert str(backbone) not in calls and str(packed) in calls and len(calls) == 3
    with backbone_output_policy(command, skip=False) as stats:
        from prody import writePDB

        writePDB(backbone, None)
        assert stats["suppressed_backbone_writes"] == 0
    assert str(backbone) in calls


def test_ambiguous_output_folder_rejected():
    with pytest.raises(ValueError, match="explicit"):
        with backbone_output_policy(["python", "run.py"], skip=True):
            pass
