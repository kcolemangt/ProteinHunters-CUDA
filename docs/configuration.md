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
| `PH_MPNN_PYTHON` | Python used to create the MPNN environment; default `python3.10` |
| `PH_MPNN_VENV` | MPNN environment directory; default `.venv-mpnn` |
| `PROTEINHUNTERS_NATIVE_ROOT` | Native checkout location for automatic MPNN discovery; default `native/colabfold-cuda` relative to the working directory |

For separately installed NVTX headers, the include directory must contain
`nvtx3/nvToolsExt.h`. Add only that header directory to `NVCC_APPEND_FLAGS`.
Do not add a different CUDA toolkit's entire include directory: it can override
the selected toolkit's runtime headers.

Individual build commands, after fetching source:

```sh
sh tools/build_native.sh
sh tools/build_gradients.sh
```

Build tools verify the complete native Git tree against `upstream.json` and refuse
uncommitted source changes. They never overwrite an existing native checkout to
resolve a version mismatch. Preserve local work before switching to a new pin.

Model weights are external to the package. `--weights-root` holds the native
`af3am-<model>` directories and their exact `.source` markers. Do not edit a marker
to bypass an incompatible checkpoint. The downloader refuses conflicting files.

Installations from a wheel provide the Python commands. Use the source checkout
or source archive for native setup scripts, tests, and examples.
