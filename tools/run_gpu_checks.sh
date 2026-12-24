#!/usr/bin/env bash
# Run the opt-in GPU checks that docs/release.md keeps separate from the CPU
# checks, and write a record alongside them.
#
#   tools/run_gpu_checks.sh <gpu-uuid-or-index> <work-dir> [lease-file] [--extended]
#
# A lease file serializes this run against other jobs on the same card: every
# scheduler here takes flock on <panel>/gpu-leases/<uuid>, so passing the same
# path makes this wait its turn instead of contending. Without one the checks
# run immediately and assume the card is free.
#
# Checks that cannot run are recorded as skipped with a reason. A local GPU run
# establishes only the cases it executed.
set -u
GPU="${1:?usage: tools/run_gpu_checks.sh <gpu> <work-dir> [lease-file] [--extended]}"
BASE="${2:?work directory required}"
case "$BASE" in /*) ;; *) BASE="$PWD/$BASE" ;; esac
LEASE="${3:-}"
EXTENDED=""
for arg in "$@"; do [ "$arg" = "--extended" ] && EXTENDED="--extended"; done
[ "$LEASE" = "--extended" ] && LEASE=""

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PROTEINHUNTERS_TEST_PYTHON:-${PH_PYTHON:-$ROOT/.venv/bin/python}}"
cd "$ROOT" || exit 1

run() {  # run <name> <logfile> <command...>
  local name="$1" log="$2"; shift 2
  local start=$SECONDS status
  if [ -n "$LEASE" ]; then
    flock "$LEASE" "$@" >"$LOGS/$log" 2>&1 && status=passed || status=failed
  else
    "$@" >"$LOGS/$log" 2>&1 && status=passed || status=failed
  fi
  printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$((SECONDS-start))" "$log" >> "$BASE/results.tsv"
  printf '%-46s %-7s %5ss\n' "$name" "$status" "$((SECONDS-start))"
}

# The gradient suites put this value straight into CUDA_VISIBLE_DEVICES, which
# numbers devices in CUDA's own order. validate_gpu.py and the workflows take an
# index in nvidia-smi's order. The two orders differ whenever the cards are not
# all the same model, so one index can mean two cards in one run: on this host
# `4` is an A100 to nvidia-smi and the T1000 to CUDA. Conditioning then runs on
# a card the release excludes, and either dies for want of memory or, worse,
# returns the T1000's miscompiled numbers. Resolve an index to its UUID here so
# every check in this script means one card. A UUID is passed through.
case "$GPU" in
  GPU-*) ;;
  ''|*[!0-9]*)
    echo "expected a GPU UUID or physical index: $GPU" >&2
    exit 2
    ;;
  *)
    GPU_UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader --id="$GPU" 2>/dev/null | tr -d '[:space:]')"
    if [ -z "$GPU_UUID" ]; then
      echo "cannot resolve GPU index $GPU to a UUID; pass the UUID instead" >&2
      exit 2
    fi
    echo "GPU $GPU is $GPU_UUID (resolved, so CUDA and nvidia-smi agree)"
    GPU="$GPU_UUID"
    ;;
esac

mkdir -p -- "$(dirname -- "$BASE")" || exit 2
if ! mkdir -- "$BASE"; then
  echo "GPU checks require a new work directory: $BASE" >&2
  exit 2
fi
BASE="$(cd "$BASE" && pwd)" || exit 2
LOGS="$BASE/logs"; mkdir -- "$LOGS" || exit 2
: > "$BASE/results.tsv"

export PH_TEST_CONDITIONING_GPU="$GPU"
export PH_TEST_RECYCLE_GPU="$GPU"

# Prefer a separately qualified ESMFold2 worker for conditioning checks when
# present. Public workflow defaults select ef2_design_server for both tiers.
if [ -z "${PH_TEST_CONDITIONING_EF2_BINARY:-}" ]; then
  for candidate in "$ROOT/build/grad/qualified_ef2_design_server" \
                   "$ROOT/build/grad/ef2_design_server"; do
    if [ -x "$candidate" ]; then
      export PH_TEST_CONDITIONING_EF2_BINARY="$candidate"
      echo "ESMFold2 worker: $candidate"
      break
    fi
  done
fi
[ -n "${PH_TEST_CONDITIONING_EF2_BINARY:-}" ] || \
  echo "warning: no ESMFold2 gradient worker found; its cases will fail, not skip"

run "gradient conditioning regressions"  conditioning.log \
    "$PYTHON" -m pytest -q -rs tests/test_gradient_conditioning_gpu.py
run "gradient recycle regressions"       recycles.log \
    "$PYTHON" -m pytest -q -rs tests/test_gradient_recycles_gpu.py

# validate_gpu.py takes a physical index, not a UUID.
INDEX="$GPU"
case "$GPU" in
  GPU-*) INDEX="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
                  | awk -F', ' -v u="$GPU" '$2==u {print $1}')" ;;
esac
if [ -n "$INDEX" ]; then
  run "prediction/generation matrix${EXTENDED:+ (extended)}" matrix.log \
      "$PYTHON" tools/validate_gpu.py --gpu "$INDEX" --output "$BASE/matrix" $EXTENDED
else
  printf '%s\tskipped\t0\t%s\n' "prediction/generation matrix" "no physical index for $GPU" \
    >> "$BASE/results.tsv"
  printf '%-46s %-7s     -   %s\n' "prediction/generation matrix" skipped "no index for $GPU"
fi

"$PYTHON" "$ROOT/tools/make_gpu_record.py" "$BASE" "$GPU"
