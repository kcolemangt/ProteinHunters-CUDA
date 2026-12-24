#!/usr/bin/env python3
"""Convert a ProteinMPNN/LigandMPNN .pt checkpoint to the flat blob cf-mpnn reads.

    python3 mpnn/convert_weights.py <checkpoint.pt> <out.bin>

Layout: a JSON manifest line (tensor name, dtype, shape, byte offset), a NUL,
then every tensor's little-endian float32 bytes in manifest order. The port
mmaps the blob and takes pointers into it; nothing is reshaped at load time.

The manifest records the checkpoint's sha256 and its num_edges/noise_level, so a
binary can refuse a blob built from a different checkpoint rather than fold with
weights nobody checked.
"""
import hashlib
import json
from pathlib import Path
import sys

def main():
    if len(sys.argv) != 3:
        print(__doc__.strip()); return 2
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    import torch
    raw = source.read_bytes()
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    state = checkpoint['model_state_dict']
    entries, blob, offset = [], bytearray(), 0
    for name, tensor in state.items():
        array = tensor.detach().cpu().contiguous().float().numpy()
        data = array.tobytes()
        entries.append({'name': name, 'shape': list(array.shape), 'offset': offset,
                        'bytes': len(data)})
        blob += data
        offset += len(data)
    manifest = {'format': 'cf-mpnn/1', 'dtype': 'float32', 'tensors': entries,
                'checkpoint': source.name,
                'checkpoint_sha256': hashlib.sha256(raw).hexdigest(),
                'num_edges': int(checkpoint.get('num_edges', 48)),
                'noise_level': float(checkpoint.get('noise_level', 0.0)),
                'parameters': sum(e['bytes'] for e in entries) // 4}
    with target.open('wb') as handle:
        handle.write(json.dumps(manifest).encode() + b'\0')
        handle.write(blob)
    print(f"{source.name}: {len(entries)} tensors, "
          f"{manifest['parameters'] / 1e6:.2f}M parameters -> {target} "
          f"({target.stat().st_size / 1e6:.1f} MB)")
    return 0

if __name__ == '__main__':
    sys.exit(main())
