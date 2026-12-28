# Licenses and model terms

The Python implementation is MIT licensed; see `LICENSE`.
The native runtime is derived from `colabfold-cuda` under its Beer-Ware notice,
preserved in `licenses/colabfold-cuda.txt` and `native/colabfold-cuda/LICENSE`.
The prepared `native/colabfold-cuda` tree fetched by `tools/prepare_native.py`
retains `colabfold-cpp`'s `cpp/LICENSE` notice.
`upstream.json` records both upstream source identities and attribution.
The repository and source distribution contain no model checkpoints or compiled binaries.

LigandMPNN source is fetched separately under its upstream MIT license. Setup
preserves that license in the checkout. NumPy, Gemmi, PyTorch, and optional
external tools (such as the `anarci` extra, HMMER, and NA-MPNN) retain their
respective upstream licenses.

MPNN checkpoints are never bundled or redistributed here. Setup downloads the
original ProteinMPNN, SolubleMPNN and LigandMPNN checkpoints from the host pinned
in `tools/mpnn-source.json`, checks each SHA-256, and converts them to native blobs on
the user's machine. Check the upstream repository terms before redistributing
converted blobs.

## Weights and validation models

Model weights are downloaded separately on the user's machine under each
publisher's own terms. See upstream
[Weights and their terms](https://github.com/sokrypton/colabfold-cuda/blob/7d04df1612aaa263fe1084a939ffab071c21210f/README.md#weights-and-their-terms).

| Validation use | Local model | Weight terms and coverage |
|---|---|---|
| Default all-atom validation | `opendde` | **Apache-2.0** — pinned to **OpenDDE 1.1.0** (`opendde/opendde.int8.bin.zst` at `R3` `6174971c...`, byte-identical to `47c4b67e...`, SHA-256 `da3189a9bd08f43a...`, `c_s = 384 / c_z = 128`); verify upstream terms before deployment. Supports cyclic relative positions and explicit polymer bonds. *(Note: `opendde_v2` in upstream `colabfold-cuda` is a separate Community-licensed file and is not included in `model_catalog.py`.)* [OpenDDE release](https://huggingface.co/aurekaresearch/OpenDDE) · [Usage](usage.md) |
| Fast all-atom validation | `openbind0` | **Apache-2.0** (~2× faster than `opendde`, supports cyclic relative positions); verify upstream terms before deployment. [OpenBind-0 release](https://openbind.uk/documents-and-tools/) · [Usage](usage.md) |
| All-atom validation | `openfold3` | **Apache-2.0** (distinct checkpoint from `openbind0` in `model_catalog.py`); verify upstream terms before deployment. [OpenFold-3 repository](https://github.com/aqlaboratory/openfold-3) · [Usage](usage.md) |
| All-atom validation | `protenix1` | **Apache-2.0** (ByteDance Protenix); verify upstream terms before deployment. [Protenix repository](https://github.com/bytedance/Protenix) · [Usage](usage.md) |
| All-atom validation | `boltz2` | **MIT**; verify upstream terms before deployment. Supports cyclic relative positions and explicit polymer bonds. [Boltz repository](https://github.com/jwohlwend/boltz#license) · [Usage](usage.md) |
| Fast protein-only backup | `esmfold2`, `esmfold2_fast` | **MIT** weights + Biohub Acceptable Use Policy (requires companion `esmc` — ESM-C 6B, **MIT**). Fast single-sequence folding. [ESMFold2 model card](https://huggingface.co/biohub/ESMFold2) · [ESM-C 6B model card](https://huggingface.co/biohub/ESMC-6B) · [Usage](usage.md) |
| Additional open models | `rosettafold3`, `intellifold2`, `chai1`, `mol1` | `rosettafold3`: **BSD-3-Clause** (IPD RF3 release at `535beb5f...`, SHA-256 `485cc9fe8997a946...`, converted from [files.ipd.uw.edu/pub/rf3/](https://files.ipd.uw.edu/pub/rf3/) / [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry)); `intellifold2`: **Apache-2.0** ([IntelliFold](https://huggingface.co/intelligenAI/intellifold)); `chai1`: **Apache-2.0** code & weights since v0.4.2 ([chai-lab](https://github.com/chaidiscovery/chai-lab#license), companion `esm2` 3B **MIT** [facebookresearch/esm](https://github.com/facebookresearch/esm)); `mol1`: **Apache-2.0** ([Mol-1](https://github.com/molence/Mol-1)). |

Validation defaults to **`opendde`** in `proteinhunters-predict`, where
`--model openfold3` aliases to the `openbind0` checkpoint; `--model boltz2` and
`--model esmfold2` are also available. In `proteinhunters-generate`, `--model`
and `--cycle-models` pass `openfold3` and `openbind0` through as distinct
checkpoints matching `model_catalog.py`.
