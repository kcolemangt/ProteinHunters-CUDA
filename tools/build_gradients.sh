#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
: "${PH_CXX:?Set PH_CXX to a CUDA-compatible compiler}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit}"
SOURCE="$ROOT/native/colabfold-cuda"
python3 "$ROOT/tools/prepare_native.py"
mkdir -p "$ROOT/build/grad"
# CUDA_ARCHS matches build_native.sh: a space-separated list such as "80 90".
ARCH_FLAGS=""
for ARCH in ${CUDA_ARCHS:-80}; do
    ARCH_FLAGS="$ARCH_FLAGS -gencode=arch=compute_$ARCH,code=sm_$ARCH"
done
# Locate nvtx3/nvToolsExt.h for both system CUDA toolkits and conda-packaged CUDA envs.
NVTX_INC=""
for CAND in \
    "$CUDA_HOME/include" \
    "$CUDA_HOME/targets/x86_64-linux/include" \
    "$CUDA_HOME"/nsight-compute-*/host/target-linux-x64/nvtx/include \
    "$CUDA_HOME"/lib/python*/site-packages/nvidia/nvtx/include; do
    if [ -f "$CAND/nvtx3/nvToolsExt.h" ]; then
        NVTX_INC="-I$CAND"
        break
    fi
done
for PROGRAM in test_sequence_design test_af3_sequence test_design_loss test_distance_restraints design_server ef2_design_server; do
    cd "$SOURCE"
    # shellcheck disable=SC2086 # ARCH_FLAGS and NVTX_INC are deliberately word-split flag lists.
    "$CUDA_HOME/bin/nvcc" -ccbin "$PH_CXX" -std=c++17 $ARCH_FLAGS $NVTX_INC -O1 \
        --default-stream per-thread "grad/$PROGRAM.cu" \
        -o "$ROOT/build/grad/$PROGRAM.building" -lcublas -lcublasLt -ldl \
        -Xlinker -rpath -Xlinker "${CUDA_RUNTIME_LIBS:-$CUDA_HOME/targets/x86_64-linux/lib}"
    mv "$ROOT/build/grad/$PROGRAM.building" "$ROOT/build/grad/$PROGRAM"
done
