#!/bin/sh
# Build the pinned native backend with upstream's build procedure.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SOURCE="$ROOT/native/colabfold-cuda"
# The native source is used exactly as pinned in upstream.json; nothing is patched here.
python3 "$ROOT/tools/prepare_native.py"
: "${PH_CXX:?Set PH_CXX to a CUDA-compatible C++ compiler}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit directory}"
mkdir -p "$ROOT/build/toolchain"
cat > "$ROOT/build/toolchain/g++" <<'WRAPPER'
#!/bin/sh
exec "$PH_CXX" "$@" -ldl
WRAPPER
cat > "$ROOT/build/toolchain/nvcc" <<'WRAPPER'
#!/bin/sh
exec "$CUDA_HOME/bin/nvcc" -ccbin "$PH_CXX" "$@"
WRAPPER
chmod +x "$ROOT/build/toolchain/g++" "$ROOT/build/toolchain/nvcc"
export PATH="$ROOT/build/toolchain:$CUDA_HOME/bin:$PATH"
[ "$#" -gt 0 ] || set -- af3 ef2 mpnn
exec bash "$SOURCE/build.sh" "$@" "--archs=${CUDA_ARCHS:-80}" \
    "--cuda-home=$CUDA_HOME" "--rpath=${CUDA_RUNTIME_LIBS:-$CUDA_HOME/targets/x86_64-linux/lib}"
