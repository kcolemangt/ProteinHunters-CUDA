# ProteinHunters Universe

CUDA-native structure prediction and sequence design with PercentX, Gumbel, and
hallucination workflows, iterative MPNN redesign, and explicit quality filters.

This is an experimental implementation. Execution checks do not establish binding
or scientific equivalence. The project retains the original objectives for public
functionality, compatibility, scientific coverage, and performance; incomplete
capabilities remain requirements.

## Install

Requires Linux, Git, Python 3.9 or newer, a compatible NVIDIA driver, CUDA Toolkit
12.8, and a CUDA-compatible C++17 compiler. Set `PH_CXX` and `CUDA_HOME` for your
installation. The toolkit must provide cuBLAS and `nvtx3/nvToolsExt.h`; see
[configuration](docs/configuration.md) if NVTX headers are installed separately.
Set `CUDA_ARCHS` to your GPU's compute capability digits, for example `80`.

```sh
git clone https://github.com/yehlincho/ProteinHunters-Universe.git
cd ProteinHunters-Universe
sh tools/setup.sh --skip-build
. .venv/bin/activate
sh tools/build_native.sh
sh tools/build_gradients.sh
```

Setup installs the Python package and fetches the exact native source commit.
The build commands compile the predictors, MPNN binary, and gradient workers. Both repositories are
currently private, so Git credentials need access to Universe and
`yehlincho/proteinhunters-native`.

To install the Python tools and fetch source without compiling, run
`sh tools/setup.sh --skip-build`. This does not enable GPU execution.

## Configure weights and MPNN

Structure-model weights come from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model/tree/main).
The downloader uses the model's pinned revision and verifies SHA-256 before
writing its source marker. Weights retain their upstream terms; see
[notices](docs/notices.md).

```sh
python tools/fetch_weights.py --model boltz2 --weights-root ./weights
sh tools/setup_mpnn.sh
```

MPNN setup uses Python 3.10 by default, creates `.venv-mpnn`, and fetches a pinned
LigandMPNN checkout and checksum-verified checkpoints from its upstream source.
Set `PH_MPNN_PYTHON` to another compatible Python 3.10 or 3.11 interpreter if needed.
The separate environment keeps PyTorch dependencies out of the core package.

## Generate

```sh
proteinhunters-generate \
  --input examples/design/prediction_input.json --output runs/example \
  --model boltz2 --workflow percent_x --gpu 0 --seed 7 \
  --designs 1 --cycles 1 --mpnn-samples 2 \
  --binary native/colabfold-cuda/cf-af3 --weights-root ./weights \
  --mpnn-python .venv-mpnn/bin/python \
  --mpnn-entrypoint native/LigandMPNN/run.py
```

The example is synthetic and checks execution. The output directory must be new.
Use `--workflow gumbel` for soft-sequence initialization. Hallucination additionally
requires `--featurizer native/colabfold-cuda/cpp/featurise/af3-featurise` and
`--gradient-binary build/grad/design_server`. Supported options and validation errors
are available through `proteinhunters-generate --help`.

`summary.json` separates completed attempts from accepted designs. Accepted designs
are exported under `exports/`; rejected candidates and failure records remain
available for inspection. A completed run can legitimately accept zero designs.

## Predict and validate

```sh
proteinhunters-predict --design examples/design \
  --model boltz2 --role self --output runs/refold \
  --binary native/colabfold-cuda/cf-af3 --weights-root ./weights
```

The synthetic example checks prediction execution. To validate a generated
candidate, pass its `exports/design-000` directory instead. For independent
validation, choose a
different supported model with its own weights and `--role independent`.
The CLI checks the exported sequence and target identities before refolding.
See [usage](docs/usage.md) for constraints, model selection, and output retention.

## Measured speed

One A100 80GB PCIe (driver 555.52.04, CUDA 12.8), a 94-residue binder with a
117-residue target, bucket 256, 200 diffusion steps, one sample, mixed precision.
Startup is the one-time resident-worker cost, including weight load, and is shared
by every design in the same command. Fold and apo are means over three repeats
after a warm-up design, measured by `proteinhunters-predict` and recorded in each
`metrics.json` under `stage_seconds`.

| Model | Startup (s) | Fold, 3 recycles (s) | Fold, 10 recycles (s) | Apo, 10 recycles (s) |
|---|---|---|---|---|
| `boltz2` | 2.3 | 0.94 | 1.37 | 0.74 |
| `alphafold3` | 1.7 | 0.82 | 1.19 | 0.70 |
| `rosettafold3` | 1.8 | 0.85 | 1.21 | 0.67 |
| `protenix2` | 1.2 | 1.15 | 2.00 | 0.88 |
| `openbind0` | 1.3 | 0.87 | 1.21 | 0.68 |
| `chai1` | 4.8 | 0.90 | 1.71 | 0.73 |
| `intellifold2` | 1.9 | 2.01 | 4.37 | 1.33 |
| `opendde` | 1.5 | 1.86 | 3.36 | 1.13 |
| `mol1` | 1.5 | 1.61 | 3.21 | 1.08 |
| `esmfold2` | 8.9 | 0.82 | 1.29 | 0.66 |
| `esmfold2_fast` | 9.4 | 0.71 | 0.93 | 0.57 |

These are execution timings on one machine and one input size, not a scientific
benchmark; they say nothing about prediction accuracy. Timings scale with sequence
length, bucket, recycles, and diffusion steps. Reproduce them on your own hardware
by passing several `--design` directories to one `proteinhunters-predict` command
and reading `stage_seconds` from the per-design `metrics.json`.

## Check an installation

```sh
python -m pytest -q
ruff check src tests tools
ruff format --check src tests tools
proteinhunters-generate --help
proteinhunters-predict --help
```

Tests use synthetic inputs and do not require model weights. Optional integration
checks are skipped when their external checkpoints are not configured.

The Python package is MIT licensed. Native source and model weights have separate
terms; required upstream notices are retained in `licenses/` and the native source.
