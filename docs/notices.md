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
| Default all-atom validation | `opendde` | Apache 2.0 weights (OpenDDE 1.1.0, unrestricted commercial & hosted use). Supports cyclic relative positions and explicit polymer bonds. (Note: OpenDDE-v2 in upstream `colabfold-cuda` separately carries the OpenDDE-v2 Community License requiring notice to Aureka for hosted external services.) [OpenDDE release](https://huggingface.co/aurekaresearch/OpenDDE) · [Model support](release.md#integrated-capabilities) |
| Unrestricted Apache 2.0 validation | `openfold3` (`openbind0` checkpoint) | Apache 2.0 weights (unrestricted commercial & hosted use). Supports cyclic relative positions; ~2× faster than `opendde`. [OpenBind-0 release](https://openbind.uk/documents-and-tools/) · [Model support](release.md#integrated-capabilities) |
| Unrestricted MIT validation | `boltz2` | MIT weights (unrestricted commercial & hosted use). Supports cyclic relative positions and explicit polymer bonds. [Boltz repository](https://github.com/jwohlwend/boltz#license) · [Model support](release.md#integrated-capabilities) |
| Fast protein-only backup | `esmfold2`, `esmfold2_fast` | Fast single-sequence protein-only folding (no ligands/nucleic acids). Verify the ESM-C / ESMFold2 model card terms for your deployment. |
| Additional open models | `rosettafold3`, `intellifold2`, `chai1`, `mol1` | Check each upstream publisher's repository terms (`rosettafold3`: BSD-3-Clause; `intellifold2`: Apache 2.0; `chai1`: Apache 2.0 code / check weight terms; `mol1`: Apache 2.0). |

Validation defaults to **`opendde`** (Apache 2.0 all-atom validator). You can also
select `--model openfold3` (`openbind0`, Apache 2.0, ~2× faster), `--model boltz2`
(MIT), or `--model esmfold2` (fast protein-only backup) in `proteinhunters-predict`
or via `--cycle-models` in `proteinhunters-generate`.
