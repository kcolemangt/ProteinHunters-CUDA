"""Unit tests for literature success-rate presets and ligand buriedness."""

from __future__ import annotations

from pathlib import Path

import pytest

from proteinhunters.success_rate import (
    SUCCESS_PRESETS,
    evaluate_design,
    get_preset,
    measure_ligand_buriedness,
    summarize_presets,
)


def test_default_panel_v1_and_literature_presets():
    assert "panel-v1" in SUCCESS_PRESETS
    assert {
        "protein-hunter",
        "bindcraft",
        "rfdiffusion-strict",
        "ipsae-protein",
        "ligand-pocket",
    } <= set(SUCCESS_PRESETS)

    good = {
        "iptm": 0.86,
        "plddt": 0.90,
        "apo_plddt": 0.88,
        "apo_holo_rmsd": 1.6,
        "rg": 14.2,
        "ipsae": 0.72,
        "alanine_fraction": 0.12,
        "ligand_buried_fraction": 0.84,
    }
    for name in SUCCESS_PRESETS:
        ok, reasons = evaluate_design(good, name)
        assert ok, f"{name} unexpectedly failed: {reasons}"

    weak = {
        "iptm": 0.55,
        "plddt": 0.82,
        "apo_plddt": 0.65,
        "apo_holo_rmsd": 3.1,
        "rg": 16.0,
    }
    assert evaluate_design(weak, "bindcraft")[0] is True
    assert evaluate_design(weak, "panel-v1")[0] is False
    assert evaluate_design(weak, "rfdiffusion-strict")[0] is False

    summary = summarize_presets([good, weak])
    assert summary["bindcraft"]["passed"] == 2
    assert summary["panel-v1"]["passed"] == 1


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        get_preset("nonexistent-paper")


def test_measure_ligand_buriedness_synthetic_cif(tmp_path: Path):
    # Ligand atom at origin surrounded by 6 protein carbon atoms at +/-3.2 A (deep pocket)
    cif = tmp_path / "pocket.cif"
    cif.write_text(
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.type_symbol\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "HETATM C 0.0 0.0 0.0\n"
        "ATOM C 3.2 0.0 0.0\n"
        "ATOM C -3.2 0.0 0.0\n"
        "ATOM C 0.0 3.2 0.0\n"
        "ATOM C 0.0 -3.2 0.0\n"
        "ATOM C 0.0 0.0 3.2\n"
        "ATOM C 0.0 0.0 -3.2\n"
        "#\n",
        encoding="utf-8",
    )
    res = measure_ligand_buriedness(cif)
    assert res is not None
    assert res["ligand_buried_fraction"] > 0.70
    assert res["ligand_dsasa"] > 0.0
    assert res["ligand_contacts_4_5a"] == 6
