import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from proteinhunters.featurization import prepare_protein_design


def job():
    return {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {
                "protein": {
                    "id": "B",
                    "sequence": "DE",
                    "unpairedMsa": ">q\nDE\n>h\nDF\n",
                }
            },
        ]
    }


def test_ef2_native_preparation_uses_own_dialect_and_alignments(tmp_path, monkeypatch):
    from proteinhunters.design_features import FeatureArchive

    binary = tmp_path / "ef2-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    bundle = tmp_path / "af3am-esmfold2"
    bundle.mkdir()

    def run(command, **kwargs):
        assert Path(command[0]) == binary
        assert "--fold-bundle=" + str(bundle) in command
        native_job = json.loads(
            Path(
                next(flag[6:] for flag in command if flag.startswith("--job="))
            ).read_text()
        )
        assert all(
            "unpairedMsa" not in chain["protein"] for chain in native_job["sequences"]
        )
        alignment_flags = [flag[6:] for flag in command if flag.startswith("--a3m=")]
        assert len(alignment_flags) == 1
        alignments = [Path(path).read_text() for path in alignment_flags[0].split(",")]
        assert alignments == [">query\nAA\n", ">q\nDE\n>h\nDF\n"]
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", 4),
            "meta/msa_depth": ("m", 1),
            "asym_id": ("i", np.array([0, 0, 1, 1], dtype="<i4")),
            "msa/deletion": ("t", np.ones(4, dtype="<f4")),
        }
        archive.write(Path(command[1]))

    monkeypatch.setattr(subprocess, "run", run)
    features, record = prepare_protein_design(
        json.dumps(job()).encode(),
        tmp_path / "out",
        binary=tmp_path / "af3-featurise",
        seed=7,
        msa_rows=4,
        model="esmfold2",
        fold_bundle=bundle,
    )
    archive = FeatureArchive(features)
    np.testing.assert_array_equal(archive.tensor("design_mask", "i", 4), [1, 1, 0, 0])
    np.testing.assert_array_equal(archive.tensor("target_mask", "i", 4), [0, 0, 1, 1])
    np.testing.assert_array_equal(archive.tensor("msa/deletion", "t", 4), 0)
    assert record["preparation"]["dialect"] == "ef2"


def stub_featuriser(tmp_path, monkeypatch, fail=False):
    binary = tmp_path / "featurise"
    binary.write_text("stub")
    binary.chmod(0o755)
    link = tmp_path / "af3-featurise"
    link.symlink_to(binary)

    def run(command, **kwargs):
        assert Path(command[0]).name == "af3-featurise"
        if fail:
            raise subprocess.CalledProcessError(2, command)
        out = Path(command[1])
        out.mkdir()
        arrays = [
            np.array([1, 1, 2, 2], dtype="<i4"),
            np.zeros(4, dtype="<i4"),
            np.zeros(4, dtype="<f4"),
        ]
        (out / "model.bin").write_bytes(b"".join(a.tobytes() for a in arrays))
        (out / "model.idx").write_text(
            "m batch.tokens 4\nm batch.sequences 1\nm batch.numMsa 1\ni batch.features.asymId 0 4\ni batch.msaPacked 4 4\nt batch.deletionMean 8 4\n"
        )

    monkeypatch.setattr(subprocess, "run", run)
    return link


@pytest.mark.parametrize("retention", ["standard", "debug"])
def test_native_preparation_preserves_target_and_seed(tmp_path, monkeypatch, retention):
    binary = stub_featuriser(tmp_path, monkeypatch)
    source = job()
    out = tmp_path / "out"
    features, record = prepare_protein_design(
        json.dumps(source).encode(),
        out,
        binary=binary,
        seed=7,
        msa_rows=4,
        retention=retention,
    )
    saved = json.loads((out / "placeholder.json").read_text())
    assert saved["sequences"][1:] == source["sequences"][1:]
    assert saved["sequences"][0]["protein"]["sequence"] == "AA"
    assert saved["modelSeeds"] == [8]
    assert (features / "model.bin").is_file() and record["status"] == "completed"
    assert (out / "raw").exists() == (retention == "debug")
    assert json.loads((out / "input.json").read_text()) == source


def test_failed_native_preparation_retains_evidence(tmp_path, monkeypatch):
    binary = stub_featuriser(tmp_path, monkeypatch, fail=True)
    out = tmp_path / "out"
    with pytest.raises(subprocess.CalledProcessError):
        prepare_protein_design(json.dumps(job()).encode(), out, binary=binary, seed=7)
    assert json.loads((out / "featurization.json").read_text())["status"] == "failed"
    assert (out / "placeholder.json").is_file()


def test_unsupported_conditioning_never_silently_dropped(tmp_path):
    source = job()
    source["sequences"][1]["protein"]["templates"] = [{"mmcif": "data_"}]
    with pytest.raises(ValueError, match="Template"):
        prepare_protein_design(
            json.dumps(source).encode(), tmp_path / "out", binary="missing", seed=7
        )
    assert not (tmp_path / "out").exists()


def test_a_composed_feature_model_does_not_inherit_the_af3_template_pass(tmp_path):
    "Validate and process the requested operation."
    source = job()
    source["sequences"][1]["protein"]["templates"] = [{"mmcif": "data_"}]
    with pytest.raises(ValueError, match="unverified"):
        prepare_protein_design(
            json.dumps(source).encode(),
            tmp_path / "out",
            binary="missing",
            seed=7,
            model="chai1",
        )
    assert not (tmp_path / "out").exists()


def test_alignment_trimming_preserves_query_and_wrapped_records(tmp_path, monkeypatch):
    binary = stub_featuriser(tmp_path, monkeypatch)
    source = job()
    msa = ">query\nD\nE\n>one\nDF\n>two\nDA\n"
    source["sequences"][1]["protein"]["unpairedMsa"] = msa
    _, record = prepare_protein_design(
        json.dumps(source).encode(), tmp_path / "out", binary=binary, seed=7, msa_rows=2
    )
    prepared = json.loads((tmp_path / "out/placeholder.json").read_text())
    assert (
        prepared["sequences"][1]["protein"]["unpairedMsa"] == ">query\nD\nE\n>one\nDF\n"
    )
    assert source["sequences"][1]["protein"]["unpairedMsa"] == msa
    assert record["msa_prefix_trimming"] == [
        {"chain": "B", "input_rows": 3, "kept_rows": 2}
    ]


def test_a_constrained_job_is_refused_rather_than_silently_unconditioned(tmp_path):
    """Constraints reach the featuriser and become batch.contactConditioning, but the
    gradient worker never adds the constraint table (grad/af3embed.cuh). Running anyway
    would optimise with no epitope while the job declares one."""
    import json

    import pytest

    from proteinhunters.featurization import prepare_protein_design

    job = {
        "name": "x",
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": "XXXX"}},
            {"protein": {"id": "B", "sequence": "ACDE"}},
        ],
        "constraints": [
            {"pocket": {"binder": "A", "contacts": [["B", 2]], "maxDistance": 6.0}}
        ],
    }
    with pytest.raises(ValueError, match="not yet read by the gradient worker"):
        prepare_protein_design(
            json.dumps(job).encode(),
            tmp_path / "out",
            binary="f",
            seed=1,
            model="boltz2",
        )


def test_ef2_ligand_target_is_prepared_and_flagged_by_its_missing_lm_row(
    tmp_path, monkeypatch
):
    """The ef2 dialect has no batch.isLigand: a ligand atom has no language-model row."""
    from proteinhunters.design_features import FeatureArchive

    binary = tmp_path / "ef2-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    bundle = tmp_path / "af3am-esmfold2"
    bundle.mkdir()
    ligand_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }

    def run(command, **kwargs):
        native = json.loads(
            Path(next(f[6:] for f in command if f.startswith("--job="))).read_text()
        )

        assert [set(chain) for chain in native["sequences"]] == [
            {"protein"},
            {"ligand"},
        ]
        assert [Path(f[6:]).read_text() for f in command if f.startswith("--a3m=")] == [
            ">query\nAA\n"
        ]
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", 5),
            "meta/msa_depth": ("m", 1),
            "asym_id": ("i", np.array([0, 0, 1, 1, 1], dtype="<i4")),
            "lm/token_to_row": ("i", np.array([1, 2, -1, -1, -1], dtype="<i4")),
        }
        archive.write(Path(command[1]))

    monkeypatch.setattr(subprocess, "run", run)
    features, record = prepare_protein_design(
        json.dumps(ligand_job).encode(),
        tmp_path / "out",
        binary=tmp_path / "af3-featurise",
        seed=7,
        msa_rows=4,
        model="esmfold2",
        fold_bundle=bundle,
    )
    archive = FeatureArchive(features)

    np.testing.assert_array_equal(
        archive.tensor("design_mask", "i", 5), [1, 1, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        archive.tensor("target_mask", "i", 5), [0, 0, 1, 1, 1]
    )
    assert record["status"] == "completed"


def test_ef2_refuses_a_ligand_whose_atoms_the_featuriser_did_not_flag(
    tmp_path, monkeypatch
):
    from proteinhunters.design_features import FeatureArchive

    binary = tmp_path / "ef2-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    bundle = tmp_path / "af3am-esmfold2"
    bundle.mkdir()
    ligand_job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {"ligand": {"id": "B", "ccdCodes": ["SAM"]}},
        ]
    }

    def run(command, **kwargs):
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "meta/tokens": ("m", 5),
            "meta/msa_depth": ("m", 1),
            "asym_id": ("i", np.array([0, 0, 1, 1, 1], dtype="<i4")),
            "lm/token_to_row": ("i", np.array([1, 2, 3, 4, 5], dtype="<i4")),
        }
        archive.write(Path(command[1]))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="polymer token count"):
        prepare_protein_design(
            json.dumps(ligand_job).encode(),
            tmp_path / "out",
            binary=tmp_path / "af3-featurise",
            seed=7,
            msa_rows=4,
            model="esmfold2",
            fold_bundle=bundle,
        )


def test_a_dropped_nucleic_target_is_caught_by_the_polymer_count(tmp_path, monkeypatch):
    """A nucleic target contributes one token per base to the polymer count.

    If the featuriser silently omitted the chain, the remaining tokens would still
    match the binder on its own, so the count has to include the nucleic bases for
    the omission to be visible.
    """
    from proteinhunters.design_features import FeatureArchive

    binary = tmp_path / "af3-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {"dna": {"id": "B", "sequence": "ACGT"}},
        ]
    }

    def run(command, **kwargs):
        archive = FeatureArchive.__new__(FeatureArchive)
        archive.entries = {
            "batch.tokens": ("m", 2),
            "batch.features.asymId": ("i", np.array([1, 1], dtype="<i4")),
        }
        archive.write(Path(command[1]))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="polymer token count"):
        prepare_protein_design(
            json.dumps(job).encode(),
            tmp_path / "out",
            binary=binary,
            seed=7,
            msa_rows=4,
            model="boltz2",
        )


def test_esmfold2_refuses_a_nucleic_target(tmp_path):
    """ESMFold2 reads protein chains only; a nucleic target would be dropped."""
    bundle = tmp_path / "af3am-esmfold2"
    bundle.mkdir()
    binary = tmp_path / "ef2-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {"rna": {"id": "B", "sequence": "ACGU"}},
        ]
    }
    with pytest.raises(ValueError, match="protein chains only"):
        prepare_protein_design(
            json.dumps(job).encode(),
            tmp_path / "out",
            binary=tmp_path / "af3-featurise",
            seed=7,
            model="esmfold2",
            fold_bundle=bundle,
        )


def test_nucleic_target_rejects_a_sequence_outside_its_alphabet(tmp_path):
    """U in DNA, or T in RNA, is a mistake rather than a base to featurise."""
    binary = tmp_path / "af3-featurise"
    binary.write_text("native fixture")
    binary.chmod(0o755)
    job = {
        "sequences": [
            {"protein": {"id": "A", "sequence": "XX"}},
            {"dna": {"id": "B", "sequence": "ACGU"}},
        ]
    }
    with pytest.raises(ValueError, match="DNA or RNA sequences required"):
        prepare_protein_design(
            json.dumps(job).encode(),
            tmp_path / "out",
            binary=binary,
            seed=7,
            model="boltz2",
        )
