# Configuration

Set these variables for setup and native builds:

| Variable | Meaning |
|---|---|
| `PH_CXX` | Path to a CUDA-compatible C++ compiler with floating-point `std::to_chars` support; GCC 12 is a supported choice |
| `CUDA_HOME` | CUDA Toolkit directory containing `bin/nvcc` and CUDA headers/libraries |
| `CUDA_ARCHS` | GPU compute capability digits; default `80` |
| `CUDA_RUNTIME_LIBS` | Optional runtime-library directory; defaults to `$CUDA_HOME/targets/x86_64-linux/lib` |
| `NVCC_APPEND_FLAGS` | Optional additional NVCC flags, such as `-I/path/to/nvtx/include` |
| `PH_PYTHON` | Python used to create the core environment; default `python3` |
| `PH_VENV` | Core environment directory; default `.venv` |
| `PH_INSTALLER` | Core setup installer: `auto` (uv when available), `uv`, or `pip`; uv uses the shipped lockfile |
| `PH_MPNN_PYTHON` | Python used to create the MPNN environment; default `python3.10` |
| `PH_MPNN_VENV` | MPNN environment directory; default `.venv-mpnn` |

Set these variables for runtime overrides:

| Variable | Meaning |
|---|---|
| `PROTEINHUNTERS_TEST_PYTHON` | Runtime interpreter for `tools/run_gpu_checks.sh`; overrides its legacy `PH_PYTHON` fallback and repository `.venv/bin/python` |
| `MPNN_PYTHON` | Python interpreter used by the Python MPNN backend at runtime; overridden by `--mpnn-python` |
| `PROTEINHUNTERS_NATIVE_ROOT` | Override native MPNN discovery; default `native/colabfold-cuda` inside the resolved project checkout |
| `PROTEINHUNTERS_ROOT` | Source checkout supplying conventional paths when running an installed wheel |
| `PROTEINHUNTERS_RETAIN_FEATURES` | Set to `1` to retain the exact prepared prediction inputs and their hashes for auditing; default off. An explicit `NativeSession.predict(retain_features=...)` argument takes precedence |

`PH_MPNN_PYTHON` creates the MPNN environment during setup. `MPNN_PYTHON`
selects its interpreter at runtime. These variables serve different purposes.

Retained prediction inputs live in each request's `prepared_features/` directory.
`native.json` records their tensor and file hashes, the actual featurizer arguments
and archive metadata, and the producer binary hash. Preparation and prediction
seeds are recorded separately; one must not be inferred from the other. Enable
retention for matched audits and allow for its additional disk usage.

For separately installed NVTX headers, the include directory must contain
`nvtx3/nvToolsExt.h`. Add only that header directory to `NVCC_APPEND_FLAGS`.
Do not add a different CUDA toolkit's entire include directory: it can override
the selected toolkit's runtime headers.

Individual build commands, after fetching source:

```sh
sh tools/build_native.sh
sh tools/build_gradients.sh
```

Setup restores the bundled source offline. Build tools verify the complete native Git tree against `upstream.json` and refuse
uncommitted source changes. They never overwrite an existing native checkout to
resolve a version mismatch. Preserve local work before switching to a new pin.

Model weights are external to the package. `--weights-root` holds the native
`af3am-<model>` directories and their exact `.source` markers. Do not edit a marker
to bypass an incompatible checkpoint. The downloader refuses conflicting files.

Installations from a wheel provide the Python commands. Use the source checkout
or source archive for native setup scripts, tests, and examples.
Set `PROTEINHUNTERS_ROOT=/path/to/ProteinHunters-CUDA` to use that checkout's
binaries and environments from a wheel installation. Individual path flags and
their environment variables retain precedence. Native MPNN discovery is relative
to that checkout, so changing the working directory does not change the backend.

`proteinhunters-doctor --root /path/to/checkout --model boltz2 --gpu 0 --json`
checks conventional paths and model prerequisites without allocating GPU memory.
It exits nonzero when a required component is missing. Run the doctor again with
the workflow and MPNN model you intend to use. Custom per-run binary paths still
need validation through the real workflow.

Run `proteinhunters-generate --help` to see the common options, or
`proteinhunters-generate --help-all` to list every conditioning, acceptance, and
path flag.

Generation's `--gpu` selects the physical index reported by `nvidia-smi` and
resolves it to a GPU UUID. Prediction inherits `CUDA_VISIBLE_DEVICES`; use the
GPU UUID from `nvidia-smi --query-gpu=index,uuid,name --format=csv` when selecting
a card explicitly. CUDA ordinal numbers can differ from physical indices.

## Binder conditioning during hallucination

Use `--hallucination-soft-start-lr 0.2 --hallucination-lr 0.1` to interpolate the
learning rate from 0.2 to 0.1 over the soft stage. The later stages use 0.1 with
their usual temperature scaling. With no soft-start option, the existing staged
learning-rate schedule applies. The Python API accepts `soft_start_lr` as well.

`--hallucination-preparation-seed 7` fixes feature preparation independently of
`--seed`, which still controls sequence initialization. The Python API accepts
`preparation_seed=7`. This matches the recipe screen's fixed preparation input;
the featurizer's native RNG seed is the preparation seed plus one, recorded as
`feature_seed` in the optimization summary. Feature refreshes, target contexts
and any apo-loss inputs use the same preparation seed. Omitting the option
preserves preparation from each design's seed. Prediction and MPNN retain their
own seed settings.

Endpoint loss reports refresh sequence-dependent features for the initial and
final hard sequences at the final schedule. These two scoring refreshes are
recorded under `endpoint_feature_refreshes`; optimization refreshes remain under
`feature_refreshes`. The optimizer updates and final ligand-masking regime stay
unchanged. Explicit ESM2/ESM-C dependency hashes appear separately in gradient
provenance. Earlier archived endpoint scores retain their original feature state.

Use `--generation-prediction-seed 9133 --seed 9133` to give the initial scaffold
and post-MPNN holo/apo predictions the same seed as sequence initialization.
Both explicit seed bases advance by 1000 for each generated design. With no
generation prediction-seed option, these predictions retain the fixed seed 1.
This option does not change the MPNN sampling seed or the independent
hallucination preparation seed.

### Post-MPNN assessment for model and target presets

`--hallucination-recipe panel-v1` uses the designer model for optimization and
the initial scaffold, then `opendde` by default for every ranked MPNN candidate's holo and apo
predictions. Its default budget is one redesign cycle, 16 MPNN draws, two ranked
sequences, and three prediction recycles with 200 steps and one sample.
The binder interface remains fixed at 4 Å heavy-atom contacts during MPNN.
The full ESMFold2 scaffold uses FP32 to match the recipe screen. ESMFold2-Fast
and post-MPNN assessment retain mixed precision. `--exact` selects the exact folding
path for every prediction model. Prediction provenance records each worker's
`exact` setting; this setting is independent of hallucination gradient precision.
Language-model weight storage and arithmetic are separate. In ESMFold2, a
compressed resident ESM-C tower can still use half-precision matrix products
with FP32 accumulation when the folding path uses `--exact`. Record both the
fold checkpoint and language-model dependency when comparing precision.

| Acceptance metric | Preset default |
|---|---:|
| Holo ipTM | ≥ 0.70 |
| Apo binder mean atom pLDDT | ≥ 0.70 |
| Apo-holo binder Cα RMSD | ≤ 3.5 Å |
| Holo binder Rg | < 18.5 Å |
| Apo binder Rg | < 18.5 Å |

Native pLDDT uses unrounded atom scores averaged over the binder and scaled to
0–1. This differs from a token-weighted model summary, such as Boltz2's original
`complex_plddt`. Common post-MPNN assessment applies the same atom-mean definition to
every designer. Apo-holo RMSD and both Rg values use binder Cα coordinates.

Nonfinite metrics cannot pass. Both ranked sequences receive apo assessment,
including candidates with low holo confidence. Skipping apo assessment leaves
the candidate unqualified. The default adds no alanine fraction or complex
pLDDT rejection. When several candidates pass, selection uses ipTM, then apo
binder pLDDT, apo-holo RMSD and MPNN rank.

Feature preparation uses seed 7, independent of sequence initialization. Scaffold
and holo/apo prediction seeds follow the design seed; MPNN uses its seed base
(111 by default) plus the design seed. Protein-target design inputs use 1024 MSA
rows, and ligand-target inputs use 32. Explicit seed, depth and threshold options
retain precedence. `--cycle-models` can select a different scoring model (such as
`openbind0`, `boltz2`, or `esmfold2`), and the recorded scoring model identifies
the choice in `summary.json` and `metrics.json`.

The preset prepares its binder features from a poly-A placeholder, retaining
protected identities when present. Its Gaussian/Gumbel initialization controls
optimization independently of PercentX masking.

The input screen continues on GPUs before final recipe selection. CPU tests
verify this public assessment path; reproduction of the selected complete GPU
workflows and gradient/design stability qualification remain pending.

These options describe the designed binder. Protein target alignments remain in
the input when binder query/profile settings change.

| Option | Values and meaning |
|---|---|
| `--hallucination-msa-mode integer_query` | Truncate binder query-row values to integers; `boltzdesign` is its compatibility alias |
| `--hallucination-msa-mode query_only` | Fractional binder query row with its gradient detached |
| `--hallucination-msa-mode query_grad` | Fractional binder query row with gradients |
| `--hallucination-profile-mode frozen` | Retain the prepared binder profile |
| `--hallucination-profile-mode mean` | Binder-wide mean of the integer-converted representation; requires `integer_query` |
| `--hallucination-profile-mode position` | Fractional binder profile at each position, with its gradient detached |
| `--hallucination-profile-mode position_grad` | The same fractional profile with gradients |
| `--hallucination-profile-mode argmax` | Top amino acid at each position, with its gradient detached |
| `--hallucination-profile-mode argmax_grad` | The same top-amino-acid profile with a straight-through surrogate gradient |
| `--hallucination-profile-mode zero` | Zero the binder profile |

Detaching an input path changes its gradient, while preserving its forward values.
The surrogate gradient of `argmax_grad` is a deliberate optimization rule; it is
not the mathematical derivative of the discrete argmax operation.

ESMFold2 supports `detached`, `query_only` and `query_grad` MSA modes. ESMFold2 Fast
has no query MSA encoder and supports `detached` only. Both expose the supported
per-position profile modes. These are available controls; selecting a new default
requires matched computational validation. See the
[conditioning implementation update](native-conditioning-20261216.md).

## Ligand masking during hallucination

`--hallucination-ligand-masked-steps N` starts with N binder-only updates,
then resumes full-complex optimization with the same optimizer state. The Python
API uses `ligand_masked_steps=N`; default `0` preserves normal optimization.

This opt-in control requires one protein binder, all-ligand targets and a joint
target context. Structural requirements, positive apo loss and native feature
refresh are rejected. ESMFold2 variants retain their default ESM-C refresh in
the active context. Selected masking recipes still require public-workflow GPU
qualification before becoming defaults.
