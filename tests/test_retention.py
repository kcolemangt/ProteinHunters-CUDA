import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from proteinhunters.workflows import generate, predict


@pytest.mark.parametrize("retention", ["standard", "debug"])
def test_fold_retention_preserves_scores_and_bytes(tmp_path, monkeypatch, retention):
    monkeypatch.setattr(predict, "native_plddt", lambda *args: {"plddt": 0.9})

    def fold(raw, output, **kwargs):
        assert isinstance(raw, bytes)
        output.mkdir()
        (output / "prediction_input.json").write_bytes(raw)
        structure = output / "model.cif"
        structure.write_bytes(b"original structure bytes\n")
        provenance = {"client_seconds": 0.1, "status": "completed"}
        (output / "native.json").write_text(json.dumps(provenance))
        return {
            "structure": structure,
            "provenance": provenance,
            "summary": {"ptm": 0.8, "iptm": 0.85},
            "confidence": {"pae": [[0, 2], [2, 0]], "token_chain_ids": ["A", "B"]},
        }

    template = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "AAA"}},
            {"protein": {"id": "B", "sequence": "DDD"}},
        ]
    }
    output = tmp_path / "fold"
    result = generate.score_fold(
        SimpleNamespace(predict=fold),
        template,
        "RRR",
        output,
        recycles=3,
        retention=retention,
    )
    assert Path(result["cif"]).read_bytes() == b"original structure bytes\n"
    assert result["plddt"] == 0.9 and result["iptm"] == 0.85
    assert (
        json.loads((output / "native/prediction_input.json").read_bytes())["sequences"][
            0
        ]["protein"]["sequence"]
        == "RRR"
    )
    assert (output / "prediction_input.json").exists() == (retention == "debug")
    assert (output / "native/model.cif").exists() == (retention == "debug")
    if retention == "standard":
        record = json.loads((output / "native/native.json").read_text())
        assert Path(record["published_structure"]).is_file()


def test_scoring_failure_keeps_native_structure(tmp_path, monkeypatch):
    source = tmp_path / "model.cif"
    source.write_bytes(b"evidence")

    def fail(*args):
        raise ValueError("Invalid confidence")

    monkeypatch.setattr(predict, "native_plddt", fail)
    with pytest.raises(ValueError, match="Invalid confidence"):
        predict.publish_fold(
            {"structure": source, "summary": {}, "confidence": {}}, tmp_path, "holo"
        )
    assert source.read_bytes() == b"evidence"
    assert not (tmp_path / "holo.cif").exists()


@pytest.mark.parametrize("retention", ["standard", "debug"])
def test_pdb_publication_converts_format_and_preserves_atom_scores(tmp_path, retention):
    import gemmi

    source = tmp_path / "model.pdb"
    source.write_text(
        "ATOM      1  CA  ALA A   1       1.125   2.250   3.375  1.00 91.23           C  \nEND\n"
    )
    result = {
        "structure": source,
        "summary": {"ptm": 0.8},
        "provenance": {"status": "completed"},
        "confidence": {
            "pae": [[0]],
            "token_chain_ids": ["A"],
            "atom_chain_ids": ["A"],
            "atom_plddts": [91.234567],
        },
    }
    dest, scores = predict.publish_fold(result, tmp_path, "holo", retention=retention)
    assert dest.read_text().startswith("data_")
    atom = gemmi.read_structure(str(dest))[0]["A"][0][0]
    assert atom.pos.tolist() == [1.125, 2.25, 3.375]
    assert scores["plddt"] == pytest.approx(0.91234567)
    assert scores["ranking_score"] is None
    assert source.exists() == (retention == "debug")
    record = json.loads((tmp_path / "native.json").read_text())
    assert record["published_structure_sha256"] == predict.sha256(dest)
