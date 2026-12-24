#!/bin/sh
# Install the orchestration environment and fetch the exact native source.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MODE=${1:-build}
case "$MODE" in
    build|--skip-build) ;;
    *) echo "Usage: sh tools/setup.sh [--skip-build]" >&2; exit 2 ;;
esac
VENV=${PH_VENV:-$ROOT/.venv}
INSTALLER=${PH_INSTALLER:-auto}
case "$INSTALLER" in
    auto) if command -v uv >/dev/null 2>&1; then INSTALLER=uv; else INSTALLER=pip; fi ;;
    uv|pip) ;;
    *) echo "PH_INSTALLER must be auto, uv or pip" >&2; exit 2 ;;
esac
if [ "$INSTALLER" = uv ]; then
    UV_PROJECT_ENVIRONMENT="$VENV" uv sync --project "$ROOT" --locked --extra test \
        --python "${PH_PYTHON:-python3}"
else
    "${PH_PYTHON:-python3}" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install "$ROOT[test]"
fi
# Official source archives restore the bundled native pin offline. Older
# manifests without a bundle can still fetch their pinned remote.
NATIVE=ready
if ! "$VENV/bin/python" "$ROOT/tools/prepare_native.py" --fetch; then
    if [ "$MODE" = build ]; then
        exit 1
    fi
    NATIVE=missing
fi
if [ "$MODE" = build ]; then
    : "${PH_CXX:?Set PH_CXX to a CUDA-compatible C++ compiler; see docs/configuration.md}"
    : "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit; see docs/configuration.md}"
    PATH="$VENV/bin:$PATH" sh "$ROOT/tools/build_native.sh"
    PATH="$VENV/bin:$PATH" sh "$ROOT/tools/build_gradients.sh"
fi
echo "Environment ready: $VENV"
echo "Run: . $VENV/bin/activate"
if [ "$NATIVE" = missing ]; then
    echo
    echo "The native source was NOT fetched, for the reason given above."
    echo "Working now: python -m pytest -q, proteinhunters-generate --help,"
    echo "proteinhunters-predict --help, and the whole Python API."
    echo "Needs the native source: tools/build_native.sh, tools/build_gradients.sh"
    echo "and any GPU prediction or design run."
else
    echo "Supply model weights and MPNN checkpoints before GPU inference."
    echo "Check prerequisites: $VENV/bin/proteinhunters-doctor --root $ROOT --model boltz2"
fi
