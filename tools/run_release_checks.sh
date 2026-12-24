#!/usr/bin/env bash
# Run the CPU release checks from docs/release.md against a clean checkout and
# write a machine-readable record.
#
#   tools/run_release_checks.sh <commit-ish> [parent-dir]
#
# Clones this repository at <commit-ish> into a scratch directory, so the result
# describes the commit rather than the working tree. Every check is recorded as
# passed, failed or skipped; a failure never aborts the run, because a release
# record must show what failed. GPU checks are out of scope and are listed under
# "not_run" in the record.
set -u
COMMITISH="${1:?usage: tools/run_release_checks.sh <commit-ish> [parent-dir]}"
SOURCE_REPO="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="${2:-${TMPDIR:-/tmp}}"
mkdir -p "$PARENT" || exit 1
BASE="$(mktemp -d "$PARENT/proteinhunters-release.XXXXXX")" || exit 1
BASE="$(cd "$BASE" && pwd)"
REPO="$BASE/repo"; LOGS="$BASE/logs"; OUT="$BASE/dist"
mkdir -p "$LOGS" "$OUT"
export UV_CACHE_DIR="$BASE/uv-cache"
export PROTEINHUNTERS_MSA_CACHE="$BASE/msa-cache"   # fresh cache, per docs/release.md
mkdir -p "$UV_CACHE_DIR" "$PROTEINHUNTERS_MSA_CACHE"

git clone -q --no-checkout "$SOURCE_REPO" "$REPO" || exit 1
cd "$REPO" || exit 1
git checkout -q "$COMMITISH" || exit 1
COMMIT="$(git rev-parse HEAD)"
echo "checking $COMMIT in $BASE"
: > "$BASE/results.tsv"

run() {  # run <name> <logfile> <command...>
  local name="$1" log="$2"; shift 2
  local start=$SECONDS status
  if "$@" >"$LOGS/$log" 2>&1; then status=passed; else status=failed; fi
  printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$((SECONDS-start))" "$log" >> "$BASE/results.tsv"
  printf '%-44s %-7s %4ss\n' "$name" "$status" "$((SECONDS-start))"
}
skip() { printf '%s\t%s\t0\t%s\n' "$1" skipped "$2" >> "$BASE/results.tsv"
         printf '%-44s %-7s    -   %s\n' "$1" skipped "$2"; }

run "uv sync --locked --extra test"            sync.log   uv sync --locked --extra test
run "pytest"                                   pytest.log uv run --locked python -m pytest -q -rs
run "ruff check"                               ruff.log   uv run --locked ruff check src tests tools examples
run "ruff format --check"                      fmt.log    uv run --locked ruff format --check src tests tools examples

# SOURCE_DATE_EPOCH pins the build to the commit time so the wheel is reproducible.
SDE="$(git -c log.showSignature=false log -1 --format=%ct)"
run "uv build (empty out dir)"                 build.log  env SOURCE_DATE_EPOCH="$SDE" uv build --out-dir "$OUT"
run "check_release_artifacts"                  artifacts.log uv run --locked python tools/check_release_artifacts.py "$OUT"
run "prepare_native --fetch (restore)"         native_fetch.log uv run --locked python tools/prepare_native.py --fetch
run "prepare_native (verify pin)"              native.log uv run --locked python tools/prepare_native.py

WHEEL="$(ls "$OUT"/*.whl 2>/dev/null)"; SDIST="$(ls "$OUT"/*.tar.gz 2>/dev/null)"
if [ -n "$WHEEL" ] && [ -n "$SDIST" ]; then
  WENV="$BASE/wheel-env"
  run "wheel env create"                       wenv.log     uv venv "$WENV"
  run "wheel install (separate env)"           winstall.log uv pip install --python "$WENV/bin/python" "$WHEEL"
  for cmd in proteinhunters-generate proteinhunters-predict proteinhunters-doctor; do
    run "CLI --help: $cmd"                     "cli_$cmd.log" "$WENV/bin/$cmd" --help
  done
  run "CLI --help-all: proteinhunters-generate" "cli_generate_all.log" "$WENV/bin/proteinhunters-generate" --help-all
  SENV="$BASE/sdist-env"; SDIR="$BASE/sdist-src"; mkdir -p "$SDIR"
  run "sdist env create"                       senv.log     uv venv "$SENV"
  run "sdist install + test deps"              sinstall.log uv pip install --python "$SENV/bin/python" "$SDIST" pytest ruff
  run "sdist extract"                          sextract.log tar -xzf "$SDIST" -C "$SDIR"
  SRC="$(ls -d "$SDIR"/*/ 2>/dev/null)"
  run "sdist pytest"                           spytest.log  env -C "$SRC" "$SENV/bin/python" -m pytest -q -rs
  # pyproject declares requires-python >=3.9; check the declared floor too.
  PY39="$(command -v python3.9 || true)"
  if [ -n "$PY39" ]; then
    E9="$BASE/py39-env"
    run "py3.9 env create"                     p39env.log   uv venv --python "$PY39" "$E9"
    run "py3.9 wheel install"                  p39whl.log   uv pip install --python "$E9/bin/python" "$WHEEL" pytest
    run "py3.9 CLI --help"                     p39cli.log   "$E9/bin/proteinhunters-doctor" --help
    run "py3.9 sdist pytest"                   p39test.log  env -C "$SRC" "$E9/bin/python" -m pytest -q -rs
  else
    skip "python 3.9 floor checks" "no python3.9 on PATH"
  fi
else
  skip "artifact-dependent checks" "uv build produced no wheel or sdist"
fi

uv run --locked python "$SOURCE_REPO/tools/make_release_record.py" "$COMMIT" "$BASE"
