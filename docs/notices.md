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
| Default all-atom validation | `opendde` | Apache-2.0 listed in `model_catalog.py`; verify upstream terms before deployment. Supports cyclic relative positions and explicit polymer bonds. [OpenDDE release](https://huggingface.co/aurekaresearch/OpenDDE) · [Usage](usage.md) |
| Fast all-atom validation | `openbind0` | Apache-2.0 listed in `model_catalog.py` (~2× faster than `opendde`, supports cyclic relative positions); verify upstream terms before deployment. [OpenBind-0 release](https://openbind.uk/documents-and-tools/) · [Usage](usage.md) |
| All-atom validation | `openfold3` | Apache-2.0 listed in `model_catalog.py` (distinct checkpoint from `openbind0` in `model_catalog.py`); verify upstream terms before deployment. [OpenFold-3 repository](https://github.com/aqlaboratory/openfold-3) · [Usage](usage.md) |
| All-atom validation | `protenix1` | Apache-2.0 listed in `model_catalog.py` (ByteDance Protenix); verify upstream terms before deployment. [Protenix repository](https://github.com/bytedance/Protenix) · [Usage](usage.md) |
| All-atom validation | `boltz2` | MIT listed in `model_catalog.py`; verify upstream terms before deployment. Supports cyclic relative positions and explicit polymer bonds. [Boltz repository](https://github.com/jwohlwend/boltz#license) · [Usage](usage.md) |
| Fast protein-only backup | `esmfold2`, `esmfold2_fast` | Fast single-sequence protein-only folding (no ligands/nucleic acids). Verify the ESM-C / ESMFold2 model card terms for your deployment. |
| Additional open models | `rosettafold3`, `intellifold2`, `chai1`, `mol1` | Check each upstream publisher's repository/model card terms (`rosettafold3`: BSD-3-Clause; `intellifold2`: Apache-2.0; `chai1`: Apache-2.0 code / verify weight terms; `mol1`: verify publisher terms before deployment). |

Validation defaults to **`opendde`** in `proteinhunters-predict`, where
`--model openfold3` aliases to the `openbind0` checkpoint; `--model boltz2` and
`--model esmfold2` are also available. In `proteinhunters-generate`, `--model`
and `--cycle-models` pass `openfold3` and `openbind0` through as distinct
checkpoints matching `model_catalog.py`.
