"""Private MPNN worker, launched in the explicitly configured Torch environment."""

import contextlib
import hashlib
import io
import json
import os
import runpy
import sys
import traceback
import types
from collections import OrderedDict
from pathlib import Path

from mpnn_output import backbone_output_policy


def main():
    entrypoint = Path(sys.argv[1]).resolve()
    original_hash = hashlib.sha256(entrypoint.read_bytes()).hexdigest()
    source_hashes = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in entrypoint.parent.glob("*.py")
    }
    sys.path.insert(0, str(entrypoint.parent))

    with contextlib.redirect_stdout(sys.stderr):
        for module in ("data_utils", "model_utils", "sc_utils"):
            try:
                __import__(module)
            except ImportError:
                pass
        import torch
    model_cache = None
    model_utils = sys.modules.get("model_utils")
    if model_utils is not None and hasattr(model_utils, "ProteinMPNN"):
        from mpnn_model_cache import ModelCache

        model_cache = ModelCache(torch, model_utils.ProteinMPNN)

        proxy = types.ModuleType("model_utils")
        proxy.__dict__.update(model_utils.__dict__)
        proxy.ProteinMPNN = model_cache
        sys.modules["model_utils"] = proxy
    load = torch.load
    cache = OrderedDict()
    request_weights = {}
    request_io = {"checkpoint_read_bytes": 0}

    def cached_load(path, *args, **kwargs):

        if not isinstance(path, (str, os.PathLike)):
            return load(path, *args, **kwargs)
        file = Path(path).resolve()
        content = file.read_bytes()
        request_io["checkpoint_read_bytes"] += len(content)
        digest = hashlib.sha256(content).hexdigest()
        request_weights[str(file)] = digest
        key = (str(file), digest, repr(args), repr(sorted(kwargs.items())))
        if key not in cache:
            if kwargs.get("mmap"):
                raise ValueError("Resident checkpoint loading does not support mmap")
            cache[key] = load(io.BytesIO(content), *args, **kwargs)
            if len(cache) > 4:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    torch.load = cached_load
    print(
        json.dumps(
            {"ready": True, "pid": os.getpid(), "cuda": torch.cuda.is_available()}
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request["command"]
            if Path(command[1]).resolve() != entrypoint:
                raise ValueError("Resident entrypoint cannot change")
            current_sources = {
                p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in entrypoint.parent.glob("*.py")
            }
            if current_sources.get(entrypoint) != original_hash:
                raise ValueError("MPNN entrypoint changed after worker startup")
            if current_sources != source_hashes:
                raise ValueError("MPNN source changed after worker startup")
            request_weights.clear()
            request_io["checkpoint_read_bytes"] = 0
            sys.argv = command[1:]
            code = 0
            output_stats = {}
            with (
                Path(request["log"]).open("x") as log,
                contextlib.redirect_stdout(log),
                contextlib.redirect_stderr(log),
            ):
                try:
                    with backbone_output_policy(
                        command, skip=request.get("skip_backbones", False)
                    ) as output_stats:
                        runpy.run_path(str(entrypoint), run_name="__main__")
                except SystemExit as error:
                    code = (
                        error.code
                        if isinstance(error.code, int)
                        else int(error.code is not None)
                    )
                except Exception:  # noqa: BLE001 -- Return a failed request with retained traceback.
                    traceback.print_exc()
                    code = 1
            print(
                json.dumps(
                    {
                        "returncode": code,
                        "pid": os.getpid(),
                        "checkpoint_hashes": request_weights,
                        "io": {**request_io, **output_stats},
                        "source_hashes": {
                            p.name: digest for p, digest in current_sources.items()
                        },
                        "model_cache_hits": model_cache.hits if model_cache else 0,
                        "model_cache_misses": model_cache.misses if model_cache else 0,
                    }
                ),
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 -- Protocol failures are explicit, never retried silently.
            print(json.dumps({"returncode": 1, "error": str(error)}), flush=True)


if __name__ == "__main__":
    main()
