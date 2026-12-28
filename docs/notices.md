# Licenses and model terms

The Python implementation is MIT licensed; see `LICENSE`.
The native runtime is derived from `colabfold-cuda` under its Beer-Ware notice,
preserved in `licenses/colabfold-cuda.txt` and `native/colabfold-cuda/LICENSE`.
The vendored `colabfold-cpp` dependency retains its own `cpp/LICENSE` notice.
`upstream.json` records both upstream source identities and attribution.
The repository and source distribution contain no model checkpoints or compiled binaries.

LigandMPNN source is fetched separately under its upstream MIT license. Setup
preserves that license in the checkout. NumPy, Gemmi, PyTorch, and optional
tools retain their respective upstream licenses.

MPNN checkpoints are never bundled or redistributed here. Setup downloads the
original ProteinMPNN, SolubleMPNN and LigandMPNN checkpoints from the host pinned
in `tools/mpnn-source.json`, checks each SHA-256, and converts them to native blobs on
the user's machine. Check the upstream repository terms before redistributing
converted blobs.

## Weights and validation models

Model weights are downloaded separately on the user's machine under each
publisher's own terms. See upstream
[Weights and their terms](https://github.com/sokrypton/colabfold-cuda/blob/f02dd10e7d1ea645b6a6637db4668ea4dde3dac6/README.md#weights-and-their-terms).

| Validation use | Local model | Weight terms and coverage |
|---|---|---|
| Default all-atom validation | `opendde` | **Apache-2.0** — pinned to **OpenDDE 1.1.0** (`opendde/opendde.int8.bin.zst` at `R3` `6174971c...`, byte-identical to `47c4b67e...`, SHA-256 `da3189a9bd08f43a...`, `c_s = 384 / c_z = 128`). Unrestricted commercial & hosted use; supports cyclic relative positions and explicit polymer bonds. *(Note: `opendde_v2` in upstream `colabfold-cuda` is a separate file under the OpenDDE-v2 Community License and is not included in `model_catalog.py`.)* [OpenDDE release](https://huggingface.co/aurekaresearch/OpenDDE) |
| Unrestricted Apache 2.0 validation | `openfold3`, `openbind0` | **Apache-2.0** weights (unrestricted commercial & hosted use). Supports cyclic relative positions; ~2× faster than `opendde`. [OpenFold-3](https://github.com/aqlaboratory/openfold-3) · [OpenBind-0](https://openbind.uk/documents-and-tools/) |
| Unrestricted MIT validation | `boltz2` | **MIT** weights (unrestricted commercial & hosted use). Supports cyclic relative positions and explicit polymer bonds. [Boltz repository](https://github.com/jwohlwend/boltz#license) |
| Fast protein-only backup | `esmfold2`, `esmfold2_fast` | **MIT** weights + Biohub Acceptable Use Policy (requires companion `esmc` — ESM-C 6B, **MIT**). Fast single-sequence folding. [ESMFold2 model card](https://huggingface.co/biohub/ESMFold2) · [ESM-C 6B model card](https://huggingface.co/biohub/ESMC-6B) |
| Additional open models | `rosettafold3`, `protenix1`, `intellifold2`, `chai1`, `mol1` | `rosettafold3`: **BSD-3-Clause** (IPD RF3 release at `535beb5f...`, SHA-256 `485cc9fe8997a946...`, converted from [files.ipd.uw.edu/pub/rf3/](https://files.ipd.uw.edu/pub/rf3/) / [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry)); `protenix1`: **Apache-2.0** ([Protenix](https://github.com/bytedance/Protenix)); `intellifold2`: **Apache-2.0** ([IntelliFold](https://huggingface.co/intelligenAI/intellifold)); `chai1`: **Apache-2.0** code & weights since v0.4.2 ([chai-lab](https://github.com/chaidiscovery/chai-lab#license), companion `esm2` 3B **MIT** [facebookresearch/esm](https://github.com/facebookresearch/esm)); `mol1`: **Apache-2.0** ([Mol-1](https://github.com/molence/Mol-1)). |

Validation defaults to **`opendde`** (Apache 2.0 all-atom validator). You can also
select `--model openfold3` (`openbind0`, Apache 2.0, ~2× faster), `--model boltz2`
(MIT), or `--model esmfold2` (fast protein-only backup) in `proteinhunters-predict`
or via `--cycle-models` in `proteinhunters-generate`.
