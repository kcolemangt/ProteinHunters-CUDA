"""Antibody AF3 validation keeps scaffold evidence separate from sequence design."""

import copy
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import gemmi
import pytest

from proteinhunters.framework_template import framework_template, mask_template_entry
from proteinhunters.job_spec import build
from proteinhunters.workflows import generate, predict
from tools.validate_gpu import VHH

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    job = build(binder_sequence=VHH, targets=["GGG"])
    sequence = job["sequences"][0]["protein"]["sequence"]
    specification = "27-34,52-59,98-118"
    entry, info = framework_template(
        ROOT / "examples/design/vhh-framework.cif",
        sequence,
        predict.cdr_positions(specification, len(sequence)),
        chain="A",
    )
    protein = job["sequences"][0]["protein"]
    protein.update(
        templates=[entry], pairedMsa="paired evidence", unpairedMsa="binder evidence"
    )
    config = {
        "binder_type": "antibody",
        "antibody": {
            "cdr_positions": specification,
            "framework_template_info": info,
        },
    }
    return job, config


def options(**kwargs):
    return Namespace(
        **dict(
            {
                "binder_type": None,
                "model": "alphafold3",
                "framework_template": None,
                "framework_template_chain": None,
                "framework_template_positions": None,
                "no_framework_template": False,
                "cdr_positions": None,
                "template_free_check": False,
            },
            **kwargs,
        )
    )


def test_primary_and_secondary_keep_sequences_and_target_evidence_identical():
    job, config = fixture()
    before = copy.deepcopy(job)
    primary, metadata = predict.prepare_antibody_validation(job, config, options())
    secondary, other = predict.prepare_antibody_validation(
        job, config, options(), template_free=True
    )
    assert job == before
    assert (
        primary["sequences"][1:] == secondary["sequences"][1:] == job["sequences"][1:]
    )
    a = primary["sequences"][0]["protein"]
    b = secondary["sequences"][0]["protein"]
    assert a["sequence"] == b["sequence"] == job["sequences"][0]["protein"]["sequence"]
    assert not a["pairedMsa"] and not a["unpairedMsa"]
    assert not b["pairedMsa"] and not b["unpairedMsa"]
    assert a["templates"] and not b["templates"]
    assert metadata["antibody_conditioning"] == "single_sequence_framework_template"
    assert other["template_free_secondary"]
    assert not set(a["templates"][0]["queryIndices"]) & predict.cdr_positions(
        "27-34,52-59,98-118", len(a["sequence"])
    )


def test_missing_or_changed_scaffold_is_an_explicit_failure():
    job, config = fixture()
    job["sequences"][0]["protein"]["templates"] = []
    with pytest.raises(ValueError, match="known framework template"):
        predict.prepare_antibody_validation(job, config, options())
    output, info = predict.prepare_antibody_validation(
        job, config, options(no_framework_template=True)
    )
    assert not output["sequences"][0]["protein"]["templates"]
    assert info["antibody_conditioning"] == "single_sequence_only"
    job, config = fixture()
    config["antibody"]["framework_template_info"]["masked_mmcif_sha256"] = "changed"
    with pytest.raises(ValueError, match="differs from its provenance"):
        predict.prepare_antibody_validation(job, config, options())


def test_old_exports_can_supply_parent_framework_explicitly():
    job, config = fixture()
    output, info = predict.prepare_antibody_validation(
        job,
        {},
        options(
            binder_type="antibody",
            framework_template=ROOT / "examples/design/vhh-framework.cif",
            framework_template_chain="A",
            cdr_positions=config["antibody"]["cdr_positions"],
        ),
    )
    assert output["sequences"][0]["protein"]["templates"]
    assert (
        info["framework_template"]["source_sha256"]
        == hashlib.sha256(
            (ROOT / "examples/design/vhh-framework.cif").read_bytes()
        ).hexdigest()
    )


def test_non_antibody_and_other_models_keep_their_existing_input():
    job = build(binder_sequence="ACDEFG", targets=["GGG"])
    assert predict.prepare_antibody_validation(job, {}, options()) == (job, {})
    assert predict.prepare_antibody_validation(
        job, {"binder_type": "antibody"}, options(model="boltz2")
    ) == (job, {})
    with pytest.raises(ValueError, match="require an antibody"):
        predict.prepare_antibody_validation(job, {}, options(template_free_check=True))


def test_sparse_template_mapping_survives_changed_cdr_identities():
    job, config = fixture()
    protein = job["sequences"][0]["protein"]
    cdrs = predict.cdr_positions(
        config["antibody"]["cdr_positions"], len(protein["sequence"])
    )
    sequence = "".join(
        "W" if i in cdrs else aa for i, aa in enumerate(protein["sequence"])
    )
    masked = mask_template_entry(protein["templates"][0], sequence, cdrs)
    assert masked["queryIndices"] == protein["templates"][0]["queryIndices"]
    doc = gemmi.make_structure_from_block(
        gemmi.cif.read_string(masked["mmcif"]).sole_block()
    )
    assert len(doc[0]) == 1
    assert len(doc[0][0]) == len(masked["queryIndices"])
    position = masked["queryIndices"][0]
    sequence = (
        sequence[:position]
        + ("W" if sequence[position] != "W" else "A")
        + sequence[position + 1 :]
    )
    with pytest.raises(ValueError, match="framework identity differs"):
        mask_template_entry(protein["templates"][0], sequence, cdrs)


def test_export_preserves_antibody_policy_without_external_parent_path(tmp_path):
    job, config = fixture()
    targets = hashlib.sha256(
        json.dumps(job["sequences"][1:], sort_keys=True).encode()
    ).hexdigest()
    paths = generate.export_designs(
        tmp_path,
        job,
        [{"binder_seq": job["sequences"][0]["protein"]["sequence"]}],
        targets,
        "boltz2",
        antibody=config["antibody"],
    )
    exported = predict.read(Path(paths[0]) / "configuration.json")
    assert exported["binder_type"] == "antibody"
    assert exported["antibody"] == config["antibody"]
    saved, _, _, _, _ = predict.check_design(
        Path(paths[0]), "alphafold3", "independent"
    )
    prepared, _ = predict.prepare_antibody_validation(saved, exported, options())
    assert prepared["sequences"][0]["protein"]["templates"]


def test_cached_framework_mapping_must_match_its_provenance():
    job, config = fixture()
    entry = job["sequences"][0]["protein"]["templates"][0]
    seen = {}
    for index, position in enumerate(entry["queryIndices"]):
        letter = job["sequences"][0]["protein"]["sequence"][position]
        if letter in seen:
            first = seen[letter]
            entry["templateIndices"][first], entry["templateIndices"][index] = (
                entry["templateIndices"][index],
                entry["templateIndices"][first],
            )
            break
        seen[letter] = index
    else:
        raise AssertionError("Fixture needs two identical framework residues")
    with pytest.raises(ValueError, match="residue mapping differs from its provenance"):
        predict.prepare_antibody_validation(job, config, options())
