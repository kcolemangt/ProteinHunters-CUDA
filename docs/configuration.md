# Configuration

Set these variables before building:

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
| `PROTEINHUNTERS_NATIVE_ROOT` | Override native MPNN discovery; default `native/colabfold-cuda` inside the resolved project checkout |
| `PROTEINHUNTERS_ROOT` | Source checkout supplying conventional paths when running an installed wheel |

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
Set `PROTEINHUNTERS_ROOT=/path/to/ProteinHunters-Universe` to use that checkout's
binaries and environments from a wheel installation. Individual path flags and
their environment variables retain precedence. Native MPNN discovery is relative
to that checkout, so changing the working directory does not change the backend.

`proteinhunters-doctor --root /path/to/checkout --model boltz2 --gpu 0 --json`
checks conventional paths and model prerequisites without allocating GPU memory.
It exits nonzero when a required component is missing. Run the doctor again with
the workflow and MPNN model you intend to use. Custom per-run binary paths still
need validation through the real workflow.

Generation's `--gpu` selects the physical index reported by `nvidia-smi` and
resolves it to a GPU UUID. Prediction inherits `CUDA_VISIBLE_DEVICES`; use the
GPU UUID from `nvidia-smi --query-gpu=index,uuid,name --format=csv` when selecting
a card explicitly. CUDA ordinal numbers can differ from physical indices.
