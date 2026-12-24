"""Bounded inference-model reuse with exact constructor RNG-state replay.

Loaded only in the private Torch worker. New RNG states construct normally;
repeated states replay the observed transition, without guessing draw counts.
"""

import hashlib
from collections import OrderedDict


class ModelCache:
    def __init__(self, torch, constructor, limit=4):
        self.torch, self.constructor, self.limit = torch, constructor, limit
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def __call__(self, *args, **kwargs):
        torch = self.torch
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        digest = hashlib.sha256(cpu.numpy().tobytes())
        for state in cuda:
            digest.update(state.cpu().numpy().tobytes())
        key = (repr(args), repr(sorted(kwargs.items())), digest.hexdigest())
        if key in self.entries:
            self.hits += 1
            model, after_cpu, after_cuda = self.entries[key]
            torch.set_rng_state(after_cpu)
            if after_cuda:
                torch.cuda.set_rng_state_all(after_cuda)
            self.entries.move_to_end(key)
            return model
        self.misses += 1
        model = self.constructor(*args, **kwargs)
        after_cpu = torch.get_rng_state().clone()
        after_cuda = torch.cuda.get_rng_state_all() if cuda else []

        load_state = model.load_state_dict
        loaded = [None, None, None]

        def load_once(state, *positional, **named):
            options = (repr(positional), repr(sorted(named.items())))
            if state is loaded[0] and options == loaded[1]:
                return loaded[2]
            result = load_state(state, *positional, **named)
            loaded[:] = [state, options, result]
            return result

        model.load_state_dict = load_once
        self.entries[key] = model, after_cpu, after_cuda
        if len(self.entries) > self.limit:
            self.entries.popitem(last=False)
        return model
