"""Exact model identities in the pinned colabfold-cuda AF3-family predictor.

Source: cpp/featurise/fetch.h at upstream.json's commit. Do not alias models
with different architectures or checkpoints merely because names are similar.
"""

from pathlib import Path

R2 = "98f787eacd6e49cdba88e044622773a8702f03fe"
EF2_REVISION = "6527d516857d9006063536809505951e2c30df9f"
BASE = "https://huggingface.co/sokrypton/af3-any-model/resolve/"

MODELS = {
    "alphafold3": ("af3", "alphafold3/af3.int8.bin.zst", R2),
    "boltz2": (
        "boltz2",
        "boltz2/boltz2.int8.bin.zst",
        "ba282d31e471ec044458e8653dcbbe22150ff346",
    ),
    "rosettafold3": (
        "rosettafold3",
        "rosettafold3/rosettafold3.int8.bin.zst",
        "535beb5f1c0f3849d23dcdc9c28a3d2338173266",
    ),
    "opendde": ("opendde", "opendde/opendde.int8.bin.zst", R2),
    "protenix2": ("protenix2", "protenix/protenix2.int8.bin.zst", R2),
    "intellifold2": ("intellifold2", "intellifold2/intellifold2.int8.bin.zst", R2),
    "openbind0": ("openbind0", "openfold3/openbind0.int8.bin.zst", R2),
    "mol1": (
        "mol1",
        "mol1/mol1.int8.bin.zst",
        "1b41e3337b861081c321420c3f4a40ff9e2a6044",
    ),
    "chai1": (
        "chai1",
        "chai1/chai1.int8.bin.zst",
        "409646dfb573f2b008a2c96537cf2d5aca82908a",
    ),
    "esmfold2": ("esmfold2", "esmfold2/esmfold2.bin.zst", EF2_REVISION),
    "esmfold2_fast": ("esmfold2_fast", "esmfold2/esmfold2_fast.bin.zst", EF2_REVISION),
}
# Licence per model, from the model card of the repository the weights are fetched from

# original licence and belongs to its original authors". Recorded beside the revision so the

# commercially: these are the aggregator's statements, not the upstream licence files.
LICENCES = {
    "boltz2": ("MIT", "https://github.com/jwohlwend/boltz"),
    "openbind0": ("Apache-2.0", "https://github.com/aqlaboratory/openfold-3"),
    "intellifold2": ("Apache-2.0", "https://huggingface.co/intelligenAI/intellifold"),
    "opendde": ("Apache-2.0", "https://huggingface.co/aurekaresearch/OpenDDE"),
    "protenix2": ("Apache-2.0", "https://github.com/bytedance/Protenix"),
    "rosettafold3": ("BSD-3-Clause", "https://files.ipd.uw.edu/pub/rf3/"),
    "chai1": ("Apache-2.0", "https://github.com/chaidiscovery/chai-lab"),
    "mol1": (None, None),
    "esmfold2": (None, None),
    "esmfold2_fast": (None, None),
    "alphafold3": (
        "academic non-commercial, and the redistribution is in question",
        None,
    ),
}

DEPENDENCIES = {
    "chai1": [("esm2", "lm/esm2.bin.zst", R2)],
    "esmfold2": [("esmc", "lm/esmc.bin.zst", EF2_REVISION)],
    "esmfold2_fast": [("esmc", "lm/esmc.bin.zst", EF2_REVISION)],
}
COMPANIONS = {"esmfold2": "esmfold2.lm.npz", "esmfold2_fast": "esmfold2_fast.lm.npz"}
NATIVE_NAMES = {"esmfold2": "ef2", "esmfold2_fast": "ef2-fast"}

SOFT_MODELS = frozenset(
    {
        "alphafold3",
        "boltz2",
        "rosettafold3",
        "opendde",
        "protenix2",
        "intellifold2",
        "openbind0",
        "mol1",
    }
)


def local_checkpoint(root, model):
    """Check the local blob/source identity before upstream can fetch/replace it."""
    if model not in MODELS:
        raise ValueError("Native model integration unavailable: " + str(model))
    native, blob, source = _local_blob(root, MODELS[model])
    if model in COMPANIONS:
        companion = blob.parent / COMPANIONS[model]
        if not companion.is_file() or not companion.stat().st_size:
            raise FileNotFoundError(
                "Missing native companion weights: " + str(companion)
            )
    return NATIVE_NAMES.get(model, native), blob, source


def local_dependencies(root, model):
    """Validate required language-model blobs before starting the native process."""
    if model not in MODELS:
        raise ValueError("Native model integration unavailable: " + str(model))
    return [_local_blob(root, entry) for entry in DEPENDENCIES.get(model, ())]


def _local_blob(root, entry):
    native, remote, revision = entry
    directory = Path(root) / ("af3am-" + native)
    blob = directory / Path(remote).name
    if not blob.is_file() or not blob.stat().st_size:
        raise FileNotFoundError("Missing native weights: " + str(blob))
    expected = BASE + revision + "/" + remote
    source = directory / ".source"
    if source.exists():
        if source.read_text() != expected:
            raise ValueError("Native checkpoint revision mismatch: " + str(source))
    elif revision != R2:
        raise ValueError("Missing native checkpoint revision marker: " + str(source))
    return native, blob, expected
