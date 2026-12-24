"""Run `proteinhunters-generate` on the CPU with every worker and GPU call recorded.

`run_cli` calls `generate.main` with the native workers, the MPNN sessions, the
MSA search, the gradient worker and every prediction replaced by recorders, then
returns what the workflow asked of them. A test can then change one option and
assert the specific value that moves, instead of reading help text.

Nothing here is module-level state: fixtures live in a `Workspace` that builds
each file the first time it is asked for, and every patched attribute is put
back when `run_cli` returns.
"""

import argparse
import contextlib
import io
import json
import random
import subprocess
import zlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from unittest import mock

import gemmi
import numpy as np

from proteinhunters import msa as msa_module
from proteinhunters.workflows import generate

BINDER_LENGTH = 24
TARGET = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SCALARS = (int, float, str, bool, type(None))


class Workspace:
    """Scratch directory plus input files, each built the first time it is used."""

    def __init__(self, root):
        self.root = Path(root)
        self.run_count = 0

    def _make(self, name, *files):
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        for file in files:
            (path / file).write_text("x")
        return path

    msa_cache = cached_property(lambda self: self._make("msa-cache"))
    weights_root = cached_property(lambda self: self._make("weights", "placeholder"))
    alt_weights_root = cached_property(lambda self: self._make("alt-weights"))
    # FakeNativeMpnn.STARTUP_BLOB is the file the workflow looks for.
    native_mpnn_weights = cached_property(lambda self: self._make("mpnn-weights", "x"))

    @cached_property
    def native_mpnn_binary(self):
        path = self._make("native-mpnn-binary") / "cf-mpnn"
        path.write_text("x")
        return path


@dataclass
class Run:
    """What one `generate.main` call did at the recorded boundaries."""

    result: str
    calls: dict
    reads: set
    out: Path
    worker_timing: dict

    def call(self, name, index=0):
        return self.calls[name][index]

    def all_calls(self, name):
        return self.calls.get(name, [])


def _plain(value, extra=()):
    return value if isinstance(value, SCALARS + tuple(extra)) else str(value)


def _fake_structure(output, doc):
    """Write a backbone-plus-CB model with one chain per protein id in the job."""
    Path(output).mkdir(parents=True, exist_ok=True)
    structure, model = gemmi.Structure(), gemmi.Model("1")
    for row, entity in enumerate(doc["sequences"]):
        body = entity.get("protein")
        for chain_id in [] if body is None else np.atleast_1d(body["id"]):
            chain = gemmi.Chain(str(chain_id))
            for i, letter in enumerate(body["sequence"].replace("X", "A")):
                residue = gemmi.Residue()
                residue.name = gemmi.expand_one_letter(letter, gemmi.ResidueKind.AA)
                residue.seqid = gemmi.SeqId(i + 1, " ")
                for j, name in enumerate(("N", "CA", "C", "O", "CB")):
                    if name == "CB" and letter == "G":
                        continue
                    atom = gemmi.Atom()
                    atom.name, atom.element = name, gemmi.Element(name[0])
                    atom.pos = gemmi.Position(
                        i * 3.8 + 0.3 * j, 4.0 * row + (i % 2) / 2, 0.2 * j
                    )
                    residue.add_atom(atom)
                chain.add_residue(residue)
            model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    path = Path(output) / "holo.cif"
    structure.make_mmcif_document().write_file(str(path))
    return str(path)


def _random_sequences(count, length, nucleic=False, seed=0):
    rng = random.Random(seed)
    alphabet = "ACGT" if nucleic else AMINO_ACIDS
    return ["".join(rng.choice(alphabet) for _ in range(length)) for _ in range(count)]


class _Reads:
    """Names of parsed-argument attributes read after parsing finished."""

    def __init__(self):
        self.armed = False
        self.names = set()

    def namespace_class(self):
        reads = self

        class SpyNamespace(argparse.Namespace):
            def __getattribute__(self, name):
                if reads.armed and not name.startswith("__"):
                    reads.names.add(name)
                return super().__getattribute__(name)

        return SpyNamespace


def run_cli(workspace, argv):
    """Run generate.main(argv) with all boundaries recorded; restore everything."""
    calls = {}
    state = {"length": BINDER_LENGTH}
    reads = _Reads()
    workspace.run_count += 1
    out = workspace.root / f"run{workspace.run_count}"

    def record(name, **kw):
        calls.setdefault(name, []).append(kw)

    def recorder(name, skip=(), values=None):
        """A function that records its keyword arguments and returns `values()`."""

        def function(*a, **kw):
            record(
                name,
                **{k: _plain(v, (dict, list)) for k, v in kw.items() if k not in skip},
            )
            return values(**kw) if values else None

        return function

    def session(name, *keys):
        class Session:
            model = "boltz2"
            environment = {}
            STARTUP_BLOB = "x"  # the file a native MPNN session looks for

            def __init__(self, *a, **kw):
                self.weights = a[1] if len(a) > 1 else None
                extra = {k: v for k, v in kw.items() if k != "environment"}
                record(name, args=[str(x) for x in a], **dict(zip(keys, a)), **extra)

            def supports(self, *a):
                return False

            def close(self):
                pass

        return Session

    class FakeMSA:
        def __init__(self, binary, **kw):
            record(
                "MSASearch", binary=str(binary), **{k: str(v) for k, v in kw.items()}
            )

    @contextlib.contextmanager
    def fake_workers(*a, **kw):
        record(
            "started_workers",
            parallel=kw.get("parallel"),
            start_mpnn=kw.get("start_mpnn"),
        )
        yield

    def fake_score_fold(worker, doc, sequence, output, **kw):
        record(
            "score_fold", seq=sequence, recycles=kw.get("recycles"), seed=kw.get("seed")
        )
        apo = len(doc["sequences"]) == 1
        spread = zlib.crc32(sequence.encode()) % 1000 / 1000.0
        reverse = zlib.crc32(sequence[::-1].encode()) % 1000 / 1000.0
        return {
            "seq": sequence,
            "cif": _fake_structure(output, doc),
            "iptm": 0.9 if apo else 0.85 + 0.1 * reverse,
            "ipsae": 0.7,
            "plddt": (0.82 + 0.17 * spread) if apo else 0.9,
            "binder_plddt": 0.9,
            "seconds": 0.0,
            "per_target_confidence": {
                e["protein"]["id"]: {"iptm": 0.9}
                for e in doc["sequences"][1:]
                if "protein" in e
            },
        }

    real_fold = generate.fold_candidates

    def fake_fold_candidates(folder, job, sequences, directory, **kw):
        first = job["sequences"][0].get("protein", {})
        record(
            "fold_candidates",
            recycles=kw.get("recycles"),
            workers=kw.get("workers"),
            retention=kw.get("retention"),
            n=len(sequences),
            binder_templates=bool(first.get("templates")),
            cyclic=bool(first.get("cyclic")),
        )
        return real_fold(folder, job, sequences, Path(directory), **kw)

    def designed(nucleic=False):
        def values(samples=1, seed=0, fixed=None, **kw):
            sequences = _random_sequences(samples, state["length"], nucleic, seed)
            if sequences and not nucleic and state["length"] > 10 and not fixed:
                sequences[-1] = (
                    "L" * 7 + sequences[-1][7:]
                )  # a homopolymer-looking draw
            return sequences, {"seconds": 0.0}

        return values

    def fake_detect_cdr_positions(sequence, scheme="imgt"):
        record("detect_cdr_positions", scheme=scheme)
        info = {
            "numbering": "imgt",
            "definition": scheme,
            "chain_type": "H",
            "species": "x",
        }
        return "26-33,51-58,97-110", info

    real_one_design = generate.one_design

    def wrapped_one_design(args, template, index, folders, mpnn, native_mpnn=None):
        body = next(iter(template["sequences"][0].values()))
        state["length"] = len(body.get("sequence", "x" * BINDER_LENGTH))
        return real_one_design(
            args, template, index, folders, mpnn, native_mpnn=native_mpnn
        )

    def fake_nvidia_smi(cmd, **kw):
        record("nvidia-smi", index=cmd[cmd.index("-i") + 1])
        return "GPU-fake\n"

    real_build_parser = generate.build_parser

    def spying_build_parser():
        parser = real_build_parser()
        real_parse = parser.parse_args

        def parse_args(argv, namespace):
            parsed = real_parse(
                argv, namespace=reads.namespace_class()(**vars(namespace))
            )
            reads.armed = True
            return parsed

        parser.parse_args = parse_args
        return parser

    skip = ("worker", "environment", "native_worker", "native")
    patches = {
        "NativeSession": session("NativeSession", "binary", "weights", "model"),
        "MpnnSession": session("MpnnSession"),
        "MpnnNativeSession": session("MpnnNativeSession"),
        "started_workers": fake_workers,
        "score_fold": fake_score_fold,
        "fold_candidates": fake_fold_candidates,
        "redesign": recorder("redesign", skip, designed()),
        "redesign_nucleic": recorder("redesign_nucleic", skip, designed(True)),
        "hallucinate": recorder(
            "hallucinate",
            skip,
            lambda **kw: (
                _random_sequences(1, state["length"], seed=1)[0],
                {"seconds": 0.0},
            ),
        ),
        "detect_cdr_positions": fake_detect_cdr_positions,
        "binder_rg": lambda path, seq: {
            "rg_angstrom": 12.0 + zlib.crc32(seq.encode()) % 700 / 100
        },
        "binder_apo_holo_rmsd": lambda a, b: 1.0,
        "interface_residues": lambda cif, cutoff=4.0: (
            record("interface_residues", cutoff=cutoff) or {}
        ),
        "export_designs": lambda *a, **kw: [],
        "one_design": wrapped_one_design,
        "build_parser": spying_build_parser,
    }
    errors = io.StringIO()
    result = "ok"
    env = {"PROTEINHUNTERS_MSA_CACHE": str(workspace.msa_cache)}
    with contextlib.ExitStack() as stack:
        for name, value in patches.items():
            stack.enter_context(mock.patch.object(generate, name, value))
        stack.enter_context(mock.patch.object(msa_module, "MSASearch", FakeMSA))
        stack.enter_context(
            mock.patch.object(
                msa_module, "target_msas", lambda template, *a, **kw: (template, [])
            )
        )
        stack.enter_context(
            mock.patch.object(subprocess, "check_output", fake_nvidia_smi)
        )
        stack.enter_context(mock.patch.dict("os.environ", env))
        try:
            with (
                contextlib.redirect_stderr(errors),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                generate.main(list(argv) + ["--output", str(out)])
        except SystemExit as exc:
            tail = errors.getvalue().strip().splitlines()
            result = f"exit{exc.code}: {tail[-1][:300]}" if tail else f"exit{exc.code}"
        except Exception as exc:  # recorded so a test can assert on it
            result = f"exception {type(exc).__name__}: {exc}"[:300]
    performance = out / "campaign/performance.json"
    timing = (
        json.loads(performance.read_text()).get("worker_timing", {})
        if performance.exists()
        else {}
    )
    return Run(
        result=result, calls=calls, reads=reads.names, out=out, worker_timing=timing
    )
