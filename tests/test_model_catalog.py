import pytest

from proteinhunters.model_catalog import (
    BASE,
    COMPANIONS,
    MODELS,
    NATIVE_NAMES,
    R2,
    local_checkpoint,
)


@pytest.mark.parametrize("model", list(MODELS))
def test_checkpoint_identity_and_revision(tmp_path, model):
    from pathlib import Path

    native, remote, revision = MODELS[model]
    path = tmp_path / ("af3am-" + native) / Path(remote).name
    path.parent.mkdir()
    path.write_bytes(b"fixture")
    source = path.parent / ".source"
    source.write_text(BASE + revision + "/" + remote)
    if model in COMPANIONS:
        (path.parent / COMPANIONS[model]).write_bytes(b"shim")
    assert local_checkpoint(tmp_path, model) == (
        NATIVE_NAMES.get(model, native),
        path,
        source.read_text(),
    )
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="revision mismatch"):
        local_checkpoint(tmp_path, model)
    source.unlink()
    if revision == R2:
        assert local_checkpoint(tmp_path, model)[1] == path
    else:
        with pytest.raises(ValueError, match="revision marker"):
            local_checkpoint(tmp_path, model)


@pytest.mark.parametrize("model", ["protenix1", "openfold3", "unknown"])
def test_unimplemented_models_never_substitute_another_checkpoint(tmp_path, model):
    with pytest.raises(ValueError, match="unavailable"):
        local_checkpoint(tmp_path, model)


def test_chai_requires_language_model_with_exact_identity(tmp_path):
    from proteinhunters.model_catalog import local_dependencies

    with pytest.raises(FileNotFoundError, match="esm2"):
        local_dependencies(tmp_path, "chai1")
    directory = tmp_path / "af3am-esm2"
    directory.mkdir()
    blob = directory / "esm2.bin.zst"
    blob.write_bytes(b"language model")
    assert local_dependencies(tmp_path, "chai1")[0][1] == blob
    (directory / ".source").write_text("wrong revision")
    with pytest.raises(ValueError, match="revision mismatch"):
        local_dependencies(tmp_path, "chai1")
    assert local_dependencies(tmp_path, "boltz2") == []


def test_esmfold_requires_language_model_shim(tmp_path):
    directory = tmp_path / "af3am-esmfold2"
    directory.mkdir()
    (directory / "esmfold2.bin.zst").write_bytes(b"folding model")
    _, remote, revision = MODELS["esmfold2"]
    (directory / ".source").write_text(BASE + revision + "/" + remote)
    with pytest.raises(FileNotFoundError, match="companion"):
        local_checkpoint(tmp_path, "esmfold2")
