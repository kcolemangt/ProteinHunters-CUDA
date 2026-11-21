#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
: "${PH_CXX:?Set PH_CXX to a CUDA-compatible compiler}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit}"
SOURCE="$ROOT/native/colabfold-cuda"
python3 "$ROOT/tools/prepare_native.py"
mkdir -p "$ROOT/build/grad"
for PROGRAM in test_sequence_design test_af3_sequence test_design_loss design_server ef2_design_server; do
    cd "$SOURCE"
    "$CUDA_HOME/bin/nvcc" -ccbin "$PH_CXX" -std=c++17 -arch="sm_${CUDA_ARCHS:-80}" -O1 \
        --default-stream per-thread "grad/$PROGRAM.cu" \
        -o "$ROOT/build/grad/$PROGRAM.building" -lcublas -lcublasLt -ldl \
        -Xlinker -rpath -Xlinker "${CUDA_RUNTIME_LIBS:-$CUDA_HOME/targets/x86_64-linux/lib}"
    mv "$ROOT/build/grad/$PROGRAM.building" "$ROOT/build/grad/$PROGRAM"
done
