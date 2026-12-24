"""GPU regression for the full and detached sequence gradients on one prepared input."""

import argparse
import struct
import subprocess

import numpy as np


def evaluate(binary, options, recycles, detached, requests):
    command = [binary, *options, f"--recycles={recycles}"]
    if detached:
        command.append("--detach-recycle-state")
    payload = bytearray()
    for sequence, backward in requests:
        payload.extend(struct.pack("<I5f3i", 1 if backward else 2, 1, 0.5, -0.15, 21, 14, 2, 4, 1))
        payload.extend(sequence.astype("<f4", copy=False).tobytes())
    payload.extend(struct.pack("<I", 0))
    data = subprocess.run(command, input=payload, stdout=subprocess.PIPE, check=True, timeout=300).stdout
    magic, version, tokens, _, _, _ = struct.unpack_from("<6I", data)
    if magic != 0x50484355 or version not in (5, 6):
        raise ValueError("Unrecognized native protocol")
    offset = 24
    results = []
    for sequence, backward in requests:
        assert sequence.shape == (tokens, 20)
        loss, = struct.unpack_from("<f", data, offset)
        offset += 4
        grad = None
        if backward:
            grad = np.frombuffer(data, dtype="<f4", count=tokens * 20, offset=offset).reshape(tokens, 20)
            offset += grad.nbytes
            assert np.isfinite(grad).all()
        assert np.isfinite(loss)
        results.append((loss, grad))
    assert offset == len(data)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker")
    parser.add_argument("sequence", help="Prepared fixture's tokens-by-20 float32 .npy array")
    parser.add_argument("worker_options", nargs=argparse.REMAINDER, help="Native bundle and feature flags")
    args = parser.parse_args()
    x = np.load(args.sequence, allow_pickle=False)
    for recycles in (0, 1, 2):
        results = []
        for detached in (False, True):
            first, forward, repeated = evaluate(
                args.worker, args.worker_options, recycles, detached, [(x, True), (x, False), (x, True)]
            )
            np.testing.assert_allclose([forward[0], repeated[0]], first[0], atol=1e-5, rtol=0)
            np.testing.assert_allclose(repeated[1], first[1], atol=1e-5, rtol=1e-5)
            results.append(first)
        (loss, full), (other_loss, detached) = results
        np.testing.assert_allclose(other_loss, loss, atol=1e-5, rtol=0)
        difference = np.linalg.norm(full - detached)
        if recycles == 0:
            np.testing.assert_allclose(detached, full, atol=1e-5, rtol=1e-5)
        else:
            assert difference > 1e-5 and np.linalg.norm(detached) > 1e-5
        print(f"recycles={recycles} loss={loss:.7g} gradient_difference_norm={difference:.7g}", flush=True)


if __name__ == "__main__":
    main()
