#!/bin/sh
# Prepare the separate MPNN environment from its pinned public source.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV=${PH_MPNN_VENV:-$ROOT/.venv-mpnn}
"${PH_MPNN_PYTHON:-python3.10}" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install 'torch==2.5.1' 'numpy==1.23.5' 'ProDy==2.6.1' \
    'scipy==1.15.3' 'biopython>=1.79,<2' 'ml-collections>=0.1,<2' 'dm-tree>=0.1,<1'
if [ -f "$ROOT/native/LigandMPNN/.git/info/exclude" ]; then
    printf '\n/model_params/\n' >> "$ROOT/native/LigandMPNN/.git/info/exclude"
fi
"$VENV/bin/python" "$ROOT/tools/prepare_native.py" --manifest "$ROOT/mpnn-source.json" --fetch
printf '\n/model_params/\n' >> "$ROOT/native/LigandMPNN/.git/info/exclude"
"$VENV/bin/python" - "$ROOT" <<'PY'
import json
import hashlib
import sys
import urllib.request
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / 'mpnn-source.json').read_text())
params = root / manifest['source_directory'] / 'model_params'
params.mkdir(exist_ok=True)
for name, expected in manifest['checkpoints'].items():
    path = params / name
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Existing MPNN checkpoint differs: ' + name)
        continue
    temporary = path.with_suffix('.partial')
    urllib.request.urlretrieve(manifest['checkpoint_base'] + name, temporary)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
        temporary.unlink()
        raise ValueError('MPNN checkpoint checksum mismatch: ' + name)
    temporary.replace(path)
print('MPNN environment and checkpoints ready')
PY
echo "MPNN interpreter: $VENV/bin/python"
echo "MPNN entrypoint: $ROOT/native/LigandMPNN/run.py"
