"""Exact model identities in the pinned colabfold-cuda AF3-family predictor.

Source: cpp/featurise/fetch.h at upstream.json's commit. Do not alias models
with different architectures or checkpoints merely because names are similar.
"""

from pathlib import Path

R2 = "98f787eacd6e49cdba88e044622773a8702f03fe"
R3 = "6174971c32c33c5b33ae57cc1d7b1a623b663854"  # af3-any-model main, 2026-12-22: 449-wide target_feat blobs (mol1, opendde)
EF2_REVISION = "6527d516857d9006063536809505951e2c30df9f"
BASE = "https://huggingface.co/sokrypton/af3-any-model/resolve/"

MODELS = {
    "boltz2": (
        "boltz2",
        "boltz2/boltz2.int8.bin.zst",
        "ba282d31e471ec044458e8653dcbbe22150ff346",
    ),
    "rosettafold3": (
        "rosettafold3",
        "rosettafold3/rosettafold3.int8.bin.zst",
        # IPD RoseTTAFold3 (BSD-3-Clause, files.ipd.uw.edu/pub/rf3/ / RosettaCommons/foundry),
        # converted with absent s_inputs rows (rf3Absent, SHA-256 485cc9fe8997a946...).
        "535beb5f1c0f3849d23dcdc9c28a3d2338173266",
    ),
    # OpenDDE 1.1.0 (Apache-2.0, aurekaresearch/OpenDDE, c_s=384/c_z=128).
    # At R3 (6174971c...), opendde/opendde.int8.bin.zst is byte-identical to 47c4b67e...
    # (SHA-256 da3189a9bd08f43a...); it is NOT opendde_v2 (Community License, separate file).
    "opendde": ("opendde", "opendde/opendde.int8.bin.zst", R3),
    "intellifold2": ("intellifold2", "intellifold2/intellifold2.int8.bin.zst", R2),
    "openbind0": ("openbind0", "openfold3/openbind0.int8.bin.zst", R2),
    "openfold3": ("openfold3", "openfold3/openfold3.int8.bin.zst", R2),
    "protenix1": (
        "protenix1",
        "protenix/protenix1.int8.bin.zst",
        "0c7d5e70c412fec5f9dd8c3dbfa2d4fabe82c0b2",
    ),
    "mol1": (
        "mol1",
        "mol1/mol1.int8.bin.zst",
        R3,
    ),
    "chai1": (
        "chai1",
        "chai1/chai1.int8.bin.zst",
        "409646dfb573f2b008a2c96537cf2d5aca82908a",
    ),
    "esmfold2": ("esmfold2", "esmfold2/esmfold2.bin.zst", EF2_REVISION),
    "esmfold2_fast": ("esmfold2_fast", "esmfold2/esmfold2_fast.bin.zst", EF2_REVISION),
}
# License references for the exact model releases. Check the linked publisher's
# terms (including any Acceptable Use Policy) for your deployment.
LICENCES = {
    "boltz2": ("MIT", "https://github.com/jwohlwend/boltz#license"),
    "openbind0": ("Apache-2.0", "https://openbind.uk/documents-and-tools/"),
    "openfold3": ("Apache-2.0", "https://github.com/aqlaboratory/openfold-3"),
    "protenix1": ("Apache-2.0", "https://github.com/bytedance/Protenix"),
    "intellifold2": ("Apache-2.0", "https://huggingface.co/intelligenAI/intellifold"),
    "opendde": ("Apache-2.0", "https://huggingface.co/aurekaresearch/OpenDDE"),
    "rosettafold3": ("BSD-3-Clause", "https://files.ipd.uw.edu/pub/rf3/"),
    "chai1": ("Apache-2.0", "https://github.com/chaidiscovery/chai-lab#license"),
    "mol1": ("Apache-2.0", "https://github.com/molence/Mol-1"),
    "esmfold2": ("MIT", "https://huggingface.co/biohub/ESMFold2"),
    "esmfold2_fast": ("MIT", "https://huggingface.co/biohub/ESMFold2"),
}

DEPENDENCY_LICENCES = {
    "esm2": ("MIT", "https://github.com/facebookresearch/esm"),
    "esmc": ("MIT", "https://huggingface.co/biohub/ESMC-6B"),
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
        "boltz2",
        "rosettafold3",
        "opendde",
        "intellifold2",
        "openbind0",
        "openfold3",
        "protenix1",
        "mol1",
        "esmfold2",
        "esmfold2_fast",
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
