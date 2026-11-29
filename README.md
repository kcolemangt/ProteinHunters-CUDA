# ProteinHunters Universe

CUDA-native structure prediction and sequence design with PercentX, Gumbel, and
hallucination workflows, iterative MPNN redesign, and explicit quality filters.

This is an experimental alpha, version `0.1.0a1`. Everything
measured below is execution speed on one machine: none of it establishes
binding, design quality, or scientific equivalence to the tools it is compared
against. Treat an accepted design as a candidate for independent validation,
not a result.

Where a capability is missing or partial, that is a gap still to be closed
rather than a decision not to support it. Problems and questions belong in
[Issues](https://github.com/yehlincho/ProteinHunters-Universe/issues).

## What you can run today

The source checkout and source distribution include the exact native CUDA source
in `vendor/colabfold-cuda.tar.gz`, with its original license. Setup restores and
verifies the pinned Git commit and source tree **offline**. Access to the separate
native development repository is not required. Checkpoints and compiled binaries
are external; a CUDA toolkit and a compatible GPU are needed for GPU workflows.

| What | Requirements |
|---|---|
| Python package, CLI help, unit tests, example `--dry-run` | Python dependencies |
| Native build | Bundled source, Git, CUDA toolkit and C++ compiler |
| Prediction | Built predictor, model checkpoints, NVIDIA GPU |
| Generation | Prediction prerequisites and a matching MPNN checkpoint/backend |
| Antibody auto-numbering | Optional ANARCI package and HMMER on `PATH` |

The integrated model/workflow matrix is available through
`proteinhunters-doctor --list-models`. The [release notes](docs/release.md) distinguish
execution checks from scientific qualification and list the remaining limitations.

## Install

Requires Linux, Git and Python 3.9 or newer. Building the native source also
requires a compatible NVIDIA driver, CUDA Toolkit 12.8, and a CUDA-compatible
C++17 compiler. Set `PH_CXX` and `CUDA_HOME` for your installation. The toolkit
must provide cuBLAS and `nvtx3/nvToolsExt.h`; see
[configuration](docs/configuration.md) if NVTX headers are installed separately.
Set `CUDA_ARCHS` to your GPU's compute capability digits, for example `80`.

```sh
git clone https://github.com/yehlincho/ProteinHunters-Universe.git
cd ProteinHunters-Universe
sh tools/setup.sh --skip-build      # Uses uv when available; restores native source offline
. .venv/bin/activate
```

For an explicitly locked uv installation:

```sh
uv sync --locked --extra test
uv run --locked python tools/prepare_native.py --fetch
uv run --locked proteinhunters-doctor --list-models
```

Use `uv sync --locked --extra test --extra antibody` to add antibody auto-numbering.
Install HMMER separately and put `hmmscan` on `PATH`. Explicit `--cdr-positions`
works without either optional tool. `PH_INSTALLER=pip` selects the pip fallback
in `tools/setup.sh`; that fallback uses the dependency ranges rather than `uv.lock`.

That much needs no GPU. With the native source present and a CUDA toolkit
configured, compile the predictors, MPNN binary and gradient workers:

```sh
sh tools/build_native.sh
sh tools/build_gradients.sh
proteinhunters-doctor --model boltz2 --gpu 0
```

## Configure weights and MPNN

Structure-model weights come from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model/tree/main).
The downloader uses the model's pinned revision and verifies SHA-256 before
writing its source marker. Weights retain their upstream terms; see
[notices](docs/notices.md).

```sh
python tools/fetch_weights.py --model boltz2 --weights-root ./weights
sh tools/setup_mpnn.sh
```

MPNN setup uses Python 3.10 by default, creates `.venv-mpnn`, and fetches a pinned
LigandMPNN checkout and checksum-verified checkpoints from its upstream source.
Set `PH_MPNN_PYTHON` to another compatible Python 3.10 or 3.11 interpreter if needed.
The separate environment keeps PyTorch dependencies out of the core package.
When the native source is prepared, setup also converts the three verified public
MPNN checkpoints and the periodic table for `cf-mpnn`. Generation automatically
uses that backend; the Torch interpreter and Python checkpoint files are then
unnecessary at runtime. To convert an existing setup explicitly:

```sh
.venv-mpnn/bin/python tools/convert_mpnn.py
```

ABMPNN and NAMPNN checkpoints are obtained separately; the three public checkpoints
above do not substitute for them.

## Generate

A binder against PD-L1:

```sh
proteinhunters-generate --target-seq FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK --binder-length 80 \
  --model boltz2 --output runs/example
```

A target, a binder, a model and somewhere to put the result. `percent_x` is the
default workflow; `--model` stays explicit because the eleven models differ in
what they support, so choosing one is part of the experiment.

`FTVTVPKDLY...ITVKVNK` is abbreviated for the page; pass the whole sequence.
Every example here is spelled out in full in
[`examples/run_proteinhunters.py`](examples/run_proteinhunters.py), and
`--dry-run` prints the exact command without running it.

The command above is a mini-binder against a protein. The other modalities change
what the target is, or what the binder starts from, and nothing else:

```sh
# Cyclic peptide binder. --cyclic wraps the binder's relative positional
# encoding, so residue 1 sits one step from residue L.
proteinhunters-generate --target-seq FTVTVPKDLY...ITVKVNK --binder-length 20 \
  --cyclic --model boltz2 --output runs/cyclic

# Antibody CDR redesign. The framework is held; only the loops are redesigned.
# With ANARCI installed, drop --cdr-positions and the chain is numbered for you
# (--cdr-definition imgt|kabat|chothia|martin|north, default imgt - the
# definitions disagree about where a loop ends, so it picks what is redesigned).
proteinhunters-generate --target-seq FTVTVPKDLY...ITVKVNK \
  --binder-seq MEVQLVESGGG...LEHHHHHH --binder-type antibody \
  --cdr-positions 27-34,52-59,98-118 \
  --model boltz2 --output runs/antibody

# DNA target. ESMFold2 reads protein chains only, so a nucleic target needs an
# all-atom model.
proteinhunters-generate --nucleic-seq ATGCATGCATGCATGCATGC --nucleic-type dna \
  --binder-length 60 --model boltz2 --output runs/dna

# RNA target.
proteinhunters-generate --nucleic-seq AUGCAUGCAUGCAUGCAUGC --nucleic-type rna \
  --binder-length 60 --model boltz2 --output runs/rna

# Small-molecule target by CCD code. --ligand-smiles takes SMILES instead, and
# both are repeatable for more than one ligand.
proteinhunters-generate --ligand-ccd SAM --binder-length 60 \
  --model boltz2 --output runs/small_molecule

# Refine a binder you already have - from RFdiffusion, from an earlier campaign.
# --binder-seq starts the cycle from that sequence instead of a masked chain.
proteinhunters-generate --target-seq FTVTVPKDLY...ITVKVNK \
  --binder-seq GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK \
  --model boltz2 --output runs/refine
```

Each of those is runnable as-is, with full sequences and the two gradient
workflows, in [`examples/run_proteinhunters.py`](examples/run_proteinhunters.py):

```sh
python examples/run_proteinhunters.py                 # list them
python examples/run_proteinhunters.py cyclic          # run one
python examples/run_proteinhunters.py --dry-run dna_target
```

`--cyclic` is offered for the six models whose trunk reads the wrap; the CLI
names them if the chosen model is not one of them. DNA and RNA *binders*, rather
than targets, are designed by NAMPNN, which ships separately: add
`--binder-type dna|rna`, with native NAMPNN weights or
`--nampnn-entrypoint <path>/inference/run.py` for the Python backend.

The fold binary, the weights directory, the MPNN environment, the featuriser and
the gradient worker are resolved from the checkout, so a command only names what
is specific to the run. `--binary`, `--weights-root`, `--mpnn-python`,
`--mpnn-entrypoint`, `--featurizer` and `--gradient-binary` all still take a path
when one of them lives somewhere else, and an environment variable still works;
the order is flag, then environment, then the layout. Installed as a wheel, with
no `native/` beside it, there is nothing to resolve and the flags are required as
before.

The output directory must be new. Use `--workflow gumbel` for soft-sequence
initialization or `--workflow hallucination` for the gradient search. Supported
options and validation errors are available through
`proteinhunters-generate --help`.

`esmfold2` and `esmfold2_fast` fold with a different binary, `cf-ef2` rather than
`cf-af3`; this is chosen by model, so it needs no flag. The binary rejects a model
it does not serve rather than folding with it. When a cycle mixes ESMFold2 with
another model, `--cycle-models` picks the matching binary for each.

`summary.json` separates completed attempts from accepted designs. Accepted designs
are exported under `exports/`; rejected candidates and failure records remain
available for inspection. A completed run can legitimately accept zero designs.

## Predict and validate

```sh
proteinhunters-predict --design examples/design \
  --model boltz2 --role self --output runs/refold
```

The synthetic example checks prediction execution. To validate a generated
candidate, pass its `exports/design-000` directory instead. For independent
validation, choose a
different supported model with its own weights and `--role independent`.
The CLI checks the exported sequence and target identities before refolding.
See [usage](docs/usage.md) for constraints, model selection, and output retention.

## Measured speed

Every number below was measured on one A100 80GB PCIe (driver 555.52.04, CUDA
12.8), with a single job on the card at a time. These are execution timings on
one machine: they say nothing about prediction accuracy, design quality, or
binding. Except where repeats are stated, each row is one run and carries no
run-to-run variance. Hallucination is also not bit-reproducible from a seed —
the forward pass is deterministic but gradient reduction order is not, and over
125 steps that changes the resulting sequence.

Two targets recur throughout:

- **PD-L1** — the CD274 extracellular domain, 114 residues, with a 1024-row
  MSA, against a 120-residue designed binder, 234 tokens.
- **SAM** — a ligand target by CCD code, no MSA, against a 150-residue binder.

### Prediction

A 94-residue binder with a 117-residue target, bucket 256, 200 diffusion steps,
one sample, mixed precision. Startup is the one-time resident-worker cost,
including weight load, and is shared by every design in the same command. Fold
and apo are means over three repeats after a warm-up design, recorded in each
`metrics.json` under `stage_seconds`.

| Model | Startup (s) | Fold, 3 recycles (s) | Fold, 10 recycles (s) | Apo, 10 recycles (s) |
|---|---|---|---|---|
| `boltz2` | 2.3 | 0.94 | 1.37 | 0.74 |
| `alphafold3` | 1.7 | 0.82 | 1.19 | 0.70 |
| `rosettafold3` | 1.8 | 0.85 | 1.21 | 0.67 |
| `protenix2` | 1.2 | 1.15 | 2.00 | 0.88 |
| `openbind0` | 1.3 | 0.87 | 1.21 | 0.68 |
| `chai1` | 4.8 | 0.90 | 1.71 | 0.73 |
| `intellifold2` | 1.9 | 2.01 | 4.37 | 1.33 |
| `opendde` | 1.5 | 1.86 | 3.36 | 1.13 |
| `mol1` | 1.5 | 1.61 | 3.21 | 1.08 |
| `esmfold2` | 8.9 | 0.82 | 1.29 | 0.66 |
| `esmfold2_fast` | 9.4 | 0.71 | 0.93 | 0.57 |

Timings scale with sequence length, bucket, recycles, and diffusion steps.
Reproduce them by passing several `--design` directories to one
`proteinhunters-predict` command and reading `stage_seconds` from the
per-design `metrics.json`.

### Design search

Default hallucination settings: 125 steps (75 soft, 45 temperature, 5 hard),
learning rate 0.2, SGD, `gumbel_softmax` initialization, apo term off. Per-step
time is the median over steps 1-124 of `hallucination/optimization.json`; step 0
is excluded because it carries gradient-worker start-up.

| Model | PD-L1 ms/step | PD-L1 125 steps (s) | SAM ms/step | SAM 125 steps (s) |
|---|---|---|---|---|
| `alphafold3` | 506 | 74.8 | 324 | 45.2 |
| `openbind0` | 507 | 73.5 | 323 | 45.8 |
| `rosettafold3` | 568 | 80.6 | 360 | 49.3 |
| `boltz2` | 671 | 92.7 | 429 | 62.3 |
| `protenix2` | 979 | 143.5 | 604 | 83.4 |
| `chai1` | 1016 | 137.3 | 613 | 83.4 |
| `esmfold2_fast` | 1296 | 170.2 | 793 | 99.0 |
| `mol1` | 1313 | 183.3 | 806 | 112.2 |
| `opendde` | 1520 | 219.3 | 921 | 126.3 |
| `esmfold2` | 2050 | 257.5 | 1276 | 163.3 |
| `intellifold2` | 2282 | 321.7 | 1361 | 184.3 |

A step is cheaper against SAM than against PD-L1 even though the binder is
longer, because SAM carries no MSA. Alignment depth, not token count, dominates
per-step cost at these sizes.

ESMFold2 re-featurizes once per step whose hard sequence changed, 107 and 110
times in the PD-L1 runs; its per-step time includes that cost.

### Cyclic binders

`--cyclic` wraps the binder's relative positional encoding, so residue 1 sits one
step from residue L rather than L-1 steps away. The whole chain is conditioned as
a closed polymer; no bond is declared. The fold binary and the gradient worker
share that encoding, so it applies to every workflow and a cyclic search is
refolded under the same conditioning it was searched with.

Whether the ring actually closes is read off the structure: the distance from N of
residue 1 to C of residue L in the folded binder, against the same design without
the flag. A peptide bond is about 1.33 A. A 20-residue binder against PD-L1:

| Model | Cyclic N1-CL (A) | Without (A) |
|---|---|---|
| `alphafold3` | 1.24 | 40.74 |
| `opendde` | 1.25 | 30.74 |
| `openbind0` | 1.35 | 26.37 |
| `protenix2` | 1.39 | 30.15 |
| `intellifold2` | 1.40 | 26.77 |
| `boltz2` | 1.44 | 30.30 |

`--cyclic` is offered for those six. `rosettafold3` (4.50 A, from 13.24 A) and
`mol1` (8.24 A, from 37.12 A) move toward closure without reaching it, and
`chai1` and the ESMFold2 models do not read the wrap at all; the CLI refuses them
rather than designing an open chain under a cyclic label.

The wrap is an integer fold of an index, so it is not expected to cost anything.
Per-fold time with and without it, `percent_x` over eight cycles, taken separately
for the folds that carry ESMFold2-style re-featurization and those that do not:

| Model | Fold, cyclic (s) | Fold, linear (s) | Change |
|---|---|---|---|
| `alphafold3` | 0.737 | 0.737 | +0.1% |
| `boltz2` | 0.787 | 0.787 | +0.0% |
| `openbind0` | 0.788 | 0.788 | -0.0% |
| `protenix2` | 0.938 | 0.938 | +0.0% |
| `opendde` | 1.189 | 1.188 | +0.1% |
| `intellifold2` | 1.289 | 1.289 | +0.0% |

Every model lands within 0.2 percent, on both groups of folds. Cyclic
conditioning is free at this size. Reusing a repeated sequence records a zero
fold time rather than a short one, and those are excluded above; a median taken
over the raw list mixes them with the re-featurization folds and reads as a
difference that is not there.

Closure says the ring forms. It says nothing about whether the design is good.

### Design search against BoltzDesign1

BoltzDesign1 run on the same targets and binder lengths, with the same MSA,
three-stage schedule, and optimizer:

| Target | BoltzDesign1 (PyTorch) | This project, `boltz2` | Per step | Whole search |
|---|---|---|---|---|
| PD-L1 | 1.87 s/step, 254.1 s | 0.67 s/step, 92.7 s | 2.8x | 2.7x |
| SAM | 1.08 s/step, 135.3 s | 0.43 s/step, 62.3 s | 2.5x | 2.2x |

The margin is wider against PD-L1 than against SAM, consistent with alignment
depth driving per-step cost. BoltzDesign1 folds with Boltz-1 and this project
with boltz2, so this compares two implementations of the same 125-step schedule,
not the same model.

### Cost of the three workflows

PD-L1, `boltz2`, one design over one cycle with two MPNN samples, so the only
difference is the protocol:

| Workflow | Whole run (s) | Of which design search (s) |
|---|---|---|
| `percent_x` | 6.5 | n/a |
| `gumbel` | 6.4 | n/a |
| `hallucination` | 99.2 | 91.4 |

The two cycling workflows do no gradient search. Hallucination's cost is almost
entirely its 125 steps, and it buys a starting sequence the other two reach by
masking instead.

### Cycling against ProteinHunter

`percent_x` is ProteinHunter's algorithm, so the reference point is ProteinHunter
itself. Its `boltz_ph` design loop against this project's `percent_x`, both on
Boltz-2, against PD-L1: one design, eight cycles, two MPNN samples per cycle,
`percent_X` 70, MPNN seed 111, three recycles, no MSA on either side and no
cross-validation on either side. Two binder lengths.

| | 20-mer PH | 20-mer here | 120-mer PH | 120-mer here |
|---|---|---|---|---|
| Before the first cycle (s) | 60.9 | 3.2 | 112.7 | 3.4 |
| Cycle, median (s) | 122.1 | 1.93 | 347.7 | 2.10 |
| Eight cycles (s) | 973.2 | 16.8 | 2555.9 | 18.3 |
| Whole run (s) | 1036.2 | 20.0 | 2671.3 | 21.7 |
| Best ipTM reached | 0.92 | 0.92 | 0.94 | 0.94 |

Per cycle, 63x at 20 residues and 165x at 120; end to end, 52x and 123x. The gap
widens with length because ProteinHunter's cycle grows about 2.8x between the two
while this project's grows about 1.1x. Both sides reach the same ipTM at both
lengths, so the speed is not bought with design quality; the sequences differ,
and nothing here says either is the better binder.

The cycle is the unit that compares cleanly: both run one MPNN call per cycle
asking for two sequences, then fold each, so each side does 16 holo folds. MPNN
is not what separates them. This project spends 0.10 s per cycle on it at 20
residues and 0.17 s at 120; ProteinHunter spends about 6.2 s per cycle between
the cycle opening and its first fold at 120 residues. Folding is the rest.

Per holo fold this project is bimodal, two folds per cycle, one of each:

| Binder | Faster fold (s) | Slower fold (s) |
|---|---|---|
| 20 residues | 0.74 | 1.24 |
| 120 residues | 1.01 | 1.81 |

A median over the mixed set describes neither, which is why the modes are split
here. ProteinHunter does not time individual folds in its log, so no per-fold
ratio is quoted.

The apo pass is where the match is imperfect, and it does not hold equally at
both lengths. ProteinHunter runs one per sample with no switch to turn it off, so
this project was run with `--apo-check` on, which makes these numbers slower than
the `--no-apo-check` figures elsewhere on this page. It apo-checks only a
candidate that already passed its quality gate: at 20 residues that fired 9 times
against ProteinHunter's 12, but at 120 residues it never fired, so that run did 16
folds against ProteinHunter's 27. Crediting this project with the 11 missing apo
folds at its own measured fold cost adds roughly 11 s to a 21.7 s run, which
leaves the comparison in the same order of magnitude but makes the 120-residue
ratios an upper bound rather than a matched measurement.

One run per side per length, one target, one backend. The ratios are large enough
that run-to-run variation does not threaten them, but this is not a sweep.

### Cycling against the JAX ESMFold2 reference

A second baseline, kept because it isolates a different cost: the JAX ESMFold2
reference implementation, same target, binder length, seeds, and model
(`esmfold2`), one design over eight cycles with two MPNN samples.

| | PD-L1 reference | PD-L1 this project | SAM reference | SAM this project |
|---|---|---|---|---|
| First fold (s) | 91.5 | 1.7 | 129.5 | 1.2 |
| Warm fold, median (s) | 1.44 | 1.35 | 1.44 | 0.95 |
| Whole run (s) | 135.5 | 27.9 | 180.1 | 22.1 |

Steady state differs by target: 1.07x on PD-L1 but 1.5x on SAM, where the native
path folds in 0.95 s against 1.44 s. The reference takes the same 1.44 s on both
targets despite SAM being the smaller input, so the native path is the one that
gets cheaper when the alignment is dropped.

On this project's side each cycle shows one slower fold and one faster one
(1.73 s and 0.95 s on PD-L1, 1.23 s and 0.68 s on SAM): ESMFold2 re-featurizes
once per cycle and the first fold of the cycle carries that cost. The medians
above are taken over all sixteen folds, so they include it.

The whole-run difference is dominated by the first fold on both targets. That
start-up cost is not fully isolated. It is not weight loading, which takes
4.5 s, and a persistent JAX compilation cache does not remove it: the same run
took 135.5 s with the cache warm against 137.3 s without. The run log shows
every Pallas/Triton kernel missing its autotuning cache, and tokamax's
autotuning step then failing on this install with a jaxlib version mismatch, so
the time appears to go into first-use kernel compilation rather than tuning.
That makes the start-up number specific to this environment; a different
jaxlib/tokamax pairing could move it either way.

The warm-fold ratio is the part that generalizes. A longer campaign amortizes
start-up, so the whole-run figures here, 4.9x on PD-L1 and 8.1x on SAM, narrow
toward 1.07x and 1.5x as designs and cycles increase. Neither number alone
describes both regimes.

One asymmetry remains: the reference auto-enables `alanine_bias` for a
protein-free ligand target and this project does not. That biases MPNN sequence
choice, not fold cost, so the SAM timings stay comparable while the designs are
not.

## Check an installation

```sh
python -m pytest -q
ruff check src tests tools
ruff format --check src tests tools
proteinhunters-generate --help
proteinhunters-predict --help
```

Tests use synthetic inputs and do not require model weights. Optional checks
report their skip reasons with `python -m pytest -q -rs`. ANARCI/HMMER and AbNumber
enable additional antibody checks; perturbation harness tests run in their matching
CI modes. A skipped check is not evidence that the capability passed.

For real GPU execution checks, choose an available physical GPU explicitly:

```sh
python tools/validate_gpu.py --gpu 0 --extended --output runs/gpu-validation
```

This checks the supported model/workflow combinations and additional input
modalities. It preserves every attempt and the normal acceptance thresholds,
reports unsupported combinations separately, and exits nonzero on failure.
The output directory must be new. See [release validation](docs/release.md).

The suite is also run shuffled, in parallel, under perturbed clocks and one test
per interpreter, on every push. See [determinism](docs/determinism.md) for what
those checks are, how to run them, and how to reproduce a flake from the seed of
the run that failed.

The Python package is MIT licensed. Native source and model weights have separate
terms; required upstream notices are retained in `licenses/` and the native source.
