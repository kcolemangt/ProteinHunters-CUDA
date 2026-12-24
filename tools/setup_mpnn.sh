#!/bin/sh
# Prepare the separate MPNN environment from its pinned public source.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV=${PH_MPNN_VENV:-$ROOT/.venv-mpnn}
if [ -n "${PH_MPNN_PYTHON:-}" ]; then
    "$PH_MPNN_PYTHON" -m venv "$VENV"
elif command -v python3.10 >/dev/null 2>&1; then
    python3.10 -m venv "$VENV"
elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 --seed "$VENV"
else
    python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install 'torch==2.5.1' 'numpy==1.23.5' 'ProDy==2.6.1' \
    'scipy==1.15.3' 'biopython>=1.79,<2' 'ml-collections>=0.1,<2' 'dm-tree>=0.1,<1'
"$VENV/bin/python" "$ROOT/tools/prepare_native.py" --manifest "$ROOT/tools/mpnn-source.json" --fetch
# Keep downloaded checkpoints out of the LigandMPNN checkout's status, once.
EXCLUDE="$ROOT/native/LigandMPNN/.git/info/exclude"
if [ -f "$EXCLUDE" ] && ! grep -qx '/model_params/' "$EXCLUDE"; then
    printf '/model_params/\n' >> "$EXCLUDE"
fi
"$VENV/bin/python" - "$ROOT" <<'PY'
import json
import hashlib
import sys
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b''):
            value.update(chunk)
    return value.hexdigest()


root = Path(sys.argv[1])
manifest = json.loads((root / 'tools/mpnn-source.json').read_text())
params = root / manifest['source_directory'] / 'model_params'
params.mkdir(exist_ok=True)
for name, expected in manifest['checkpoints'].items():
    path = params / name
    if path.exists():
        if digest(path) != expected:
            raise ValueError('Existing MPNN checkpoint differs: ' + name)
        continue
    temporary = path.with_suffix('.partial')
    try:
        with urllib.request.urlopen(
            manifest['checkpoint_base'] + name, timeout=120
        ) as response, temporary.open('wb') as out:
            for chunk in iter(lambda: response.read(CHUNK), b''):
                out.write(chunk)
        if digest(temporary) != expected:
            raise ValueError('MPNN checkpoint checksum mismatch: ' + name)
        temporary.replace(path)
    finally:
        # Never leave a partial download behind for the next run to trip over.
        if temporary.exists():
            temporary.unlink()
print('MPNN environment and checkpoints ready')
PY
# Convert only the pinned, checksum-verified public checkpoints. The native
# runtime then needs neither Torch nor an unused Python checkpoint at inference.
if [ -f "$ROOT/native/colabfold-cuda/mpnn/convert_weights.py" ]; then
    "$VENV/bin/python" "$ROOT/tools/convert_mpnn.py"
else
    echo "Native source not prepared; the Torch MPNN backend is ready."
    echo "After core setup, run: $VENV/bin/python $ROOT/tools/convert_mpnn.py"
fi
echo "MPNN interpreter: $VENV/bin/python"
echo "MPNN entrypoint: $ROOT/native/LigandMPNN/run.py"
