# ProteinHunters Universe

CUDA-native structure prediction and sequence design with PercentX, Gumbel, and
hallucination workflows, iterative MPNN redesign, and explicit quality filters.

This is experimental alpha `0.1.0a1`, with tested execution paths and explicit
model-specific limits. An accepted design is a computational candidate requiring
independent validation. The execution checks and timings do not establish binding
or scientific equivalence to other implementations.

Where a capability is missing or partial, that is a gap still to be closed
rather than a decision not to support it. Problems and questions belong in
[Issues](https://github.com/yehlincho/ProteinHunters-Universe/issues).

[Install](#install) · [Model support](#model-and-workflow-support) ·
[Defaults](#common-defaults) · [Examples](#generate) ·
[Validation](#predict-and-validate) · [Speed map](#measured-speed) · [Outputs](#output-structure)

## What you can design

PercentX masks the initial binder, folds the complex, redesigns the binder with
MPNN, refolds the samples, and repeats. Gumbel replaces the initial mask with a
soft sequence. Hallucination optimizes a soft sequence through a native gradient
worker before MPNN redesign and refolding. Resident predictors and redesign
workers share startup costs across designs in the same command.

| Task | Interface and limits |
|---|---|
| New protein binder | `--binder-length` and a target |
| Refine an existing binder | `--binder-seq` and a target |
| Antibody CDR redesign, including VHH and scFv | Framework sequence and coordinates, `--binder-type antibody`, and explicit CDR intervals or ANARCI/HMMER |
| Multimer protein target | Repeat `--target-seq` or separate chains with `:` |
| Dual-target / bispecific optimization | `--target-objective dual` or `bispecific`; independent contexts and conservative per-antigen gates |
| Motif scaffolding | `--motif-structure`, selected residues and binder positions; fixed identities, distance losses and RMSD gates |
| Contact / pocket conditioning | Repeat `--contact` / `--pocket`; native hallucination losses and refold coordinate gates |
| Automatic target MSAs | `--msa-mode auto --msa-cache /shared/cache`; validated cache shared across models |
| Small-molecule target | `--ligand-ccd` or `--ligand-smiles` |
| DNA / RNA target | `--nucleic-seq` and `--nucleic-type`; ESMFold2 reads protein targets only |
| DNA / RNA binder | `--binder-type dna` or `rna`, PercentX and native NAMPNN weights or a Python NAMPNN entrypoint |
| Cyclic peptide | `--cyclic` on a qualified model; positional encoding and explicit chemical bonds have separate support gates |
| Target structural template | `--target-template`; see [usage](docs/usage.md) for conditioning limits |
| Independent assessment | Export a candidate and run `proteinhunters-predict` with another model |

The [CDR PercentX comparison](docs/cdr-percentx.md) tests 25%, 50%, 75% and 100%
with matched seeds, ABMPNN redesign and independent AF3 assessment. Higher masking
increased sequence changes and average design-model scores in that pilot; no
percentage yielded an assessed candidate passing the independent AF3 screen.
The [VHH control audit across all eleven models](docs/vhh-controls.md) shows that
this query-only AF3 setting also fails known folding controls; MSAs restore their
accuracy. Native full ESMFold2 with supplied MSAs currently requires `--exact`
for reliable structures on those controls; its fast-mode failure remains unresolved.
The [framework-MSA study](docs/antibody-msa.md) extends this to ten known VHH/scFv
constructs and 36 matched CDR design campaigns. Framework-only MSAs strongly
improve the tested AF3 VHH folds; benefits in design depend on the model and
scaffold. Antibody PercentX design can opt in with `--framework-msa parent.a3m`.
Antibody PercentX defaults to single-sequence antibody input with a masked
framework template: supply [`--framework-template parent.pdb`](docs/framework-template.md).
Only aligned non-CDR coordinates are supplied. Nine backends are qualified;
the two ESMFold2 variants require explicit `--no-framework-template` to run without
templates. `--framework-msa` remains an explicit alternative.
The [paired template-design comparison](docs/framework-template-design.md) runs
162 campaigns across the nine compatible models. Mean scores often increase,
but high-score counts change little; Protenix2 shows the clearest paired gain.
The [separate design/validation comparison](docs/antibody-template-choices.md)
isolates AF3's template input on identical sequences with antibody MSA off;
templates improve framework confidence and native-control framework accuracy.
The [eleven-designer framework-MSA comparison](docs/all-designer-framework-msa.md)
tests `--framework-msa` across every available model, with common AF3 validation of both
conditions and paired results for each scaffold.

## Model and workflow support

| Model ID | Prediction / PercentX | Gumbel | Hallucination | Cyclic wrap |
|---|:---:|:---:|:---:|:---:|
| `alphafold3` | Yes | Yes | Yes | Yes |
| `boltz2` | Yes | Yes | Yes | Yes |
| `rosettafold3` | Yes | Yes | Yes | — |
| `opendde` | Yes | Yes | Yes | Yes |
| `protenix2` | Yes | Yes | Yes | Yes |
| `intellifold2` | Yes | Yes | Yes | Yes |
| `openbind0` | Yes | Yes | Yes | Yes |
| `mol1` | Yes | Yes | Yes | — |
| `chai1` | Yes | — | Yes | — |
| `esmfold2` | Yes | — | Yes | — |
| `esmfold2_fast` | Yes | — | Yes | — |

This table describes integrated routes for protein binders with compatible
inputs. It is not an all-modality scientific qualification matrix. The CLI
refuses unsupported combinations; `proteinhunters-doctor --list-models` prints
the model gates. Both ESMFold2 variants use `cf-ef2`; the other models use
`cf-af3`. Hallucination also needs the matching gradient worker.

The [conditioning guide](docs/conditioning.md) explains motif scaffolding,
contact/pocket losses, dual/bispecific objectives and automatic shared MSA search.
These interfaces cover all 11 models for protein binders. Modified residues,
binder template/MSA updates during design and several explicit-bond routes remain
unsupported. See the
[complete release scope](docs/release.md). `openbind0` is its own model ID and
checkpoint; it does not select the original OpenFold3 implementation.

## Repository layout

| Location | Contents |
|---|---|
| `src/proteinhunters/` | Python workflows, worker adapters, metrics and input validation |
| `tools/` | Setup, native builds, checkpoint downloads/conversion and GPU validation |
| `vendor/` | Verified native source export and original commit object |
| `examples/` | Runnable modality examples and a synthetic prediction fixture |
| `tests/` | CPU regression tests and external-dependency checks |
| `docs/` | Configuration, usage, release limits, validation and historical benchmarks |
| `licenses/` | Required upstream notices |
| `uv.lock` | Locked Python dependency resolutions |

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
proteinhunters-doctor --model boltz2 --gpu 0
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

## Common defaults

These values come from the Universe generation CLI. A flag overrides its default.
Confidence thresholds are fractions between 0 and 1.

| Option | Default | Meaning |
|---|---|---|
| `--workflow` | `percent_x` | Initialization/search workflow |
| `--designs` | `2` | Independent design initializations |
| `--cycles` | `8` | MPNN redesign/refold cycles per design |
| `--mpnn-samples` | `8` | Samples per cycle; set `2` for the smaller examples below |
| `--percent-x` | `70` | Percent of binder residues initialized as X |
| `--generation-recycles` | `3` | Fold recycling budget |
| `--seed` | `0` | Design seed |
| `--mpnn-seed` | `111` | MPNN sampling seed |
| `--mpnn-temperature` | `0.1` | MPNN sampling temperature |
| `--mpnn-model` | `auto` | Ligand MPNN for ligand/nucleic targets; otherwise ABMPNN for antibody binders or soluble MPNN for protein binders |
| `--cdr-percent-x` | `100` | Percent of CDR positions eligible for redesign |
| `--framework-msa` | off | Parent-query A3M for antibody PercentX; homolog CDRs are gapped and candidate queries refreshed |
| `--high-iptm-threshold` | `0.8` | Candidate ipTM must exceed this |
| `--high-plddt-threshold` | `0.8` | Candidate complex pLDDT must exceed this |
| `--max-alanine-percentage` | `0.2` | Maximum alanine fraction |
| Apo stability check | enabled | `--no-apo-check` disables it |
| `--apo-plddt-threshold` | `0.8` | Apo confidence threshold |
| `--apo-rmsd-threshold` | `2.5` | Apo/holo RMSD threshold in angstroms |
| `--retention` | `standard` | Use `debug` to keep diagnostic copies |
| `--gpu` | `0` | Physical GPU index for generation |

`--model` is required. Native MPNN is selected when its executable and matching
checkpoint are available; otherwise the configured Torch backend is used.
`auto` does not download ABMPNN or NAMPNN. Supply those weights separately or,
for an antibody example, explicitly choose the installed `soluble_mpnn` model.

## Generate

Run these commands from the checkout after setup. The full sequences below match
the bundled examples. Each command uses a new output directory; change it for a
repeat run. The short budgets check execution and often accept zero candidates.

```sh
TARGET='FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK'

# Protein binder against PD-L1.
proteinhunters-generate --target-seq "$TARGET" --binder-length 80 \
  --model boltz2 --designs 1 --cycles 2 --mpnn-samples 2 --output runs/protein

# Cyclic positional encoding with a qualified model.
proteinhunters-generate --target-seq "$TARGET" --binder-length 20 --cyclic \
  --model boltz2 --designs 1 --cycles 2 --mpnn-samples 2 --output runs/cyclic

# Antibody CDR redesign using a checkpoint installed by setup.
VHH='MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTISRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH'
proteinhunters-generate --target-seq "$TARGET" --binder-seq "$VHH" \
  --binder-type antibody --cdr-positions 27-34,52-59,98-118 \
  --framework-template examples/design/vhh-framework.cif --framework-template-chain A \
  --mpnn-model soluble_mpnn --model boltz2 --designs 1 --cycles 2 \
  --mpnn-samples 2 --output runs/antibody

# DNA target.
proteinhunters-generate --nucleic-seq ATGCATGCATGCATGCATGC --nucleic-type dna \
  --binder-length 60 --model boltz2 --designs 1 --cycles 2 \
  --mpnn-samples 2 --output runs/dna_target

# RNA target.
proteinhunters-generate --nucleic-seq AUGCAUGCAUGCAUGCAUGC --nucleic-type rna \
  --binder-length 60 --model boltz2 --designs 1 --cycles 2 \
  --mpnn-samples 2 --output runs/rna_target

# Small-molecule target by CCD code; --ligand-smiles is also available.
proteinhunters-generate --ligand-ccd SAM --binder-length 60 \
  --model boltz2 --designs 1 --cycles 2 --mpnn-samples 2 --output runs/ligand

# Refine an existing binder sequence.
proteinhunters-generate --target-seq "$TARGET" \
  --binder-seq GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK \
  --model boltz2 --designs 1 --cycles 2 --mpnn-samples 2 --output runs/refine

# Gumbel soft-sequence initialization.
proteinhunters-generate --target-seq "$TARGET" --binder-length 80 \
  --workflow gumbel --model boltz2 --designs 1 --cycles 2 \
  --mpnn-samples 2 --output runs/gumbel

# Short gradient-search execution check; increase the search budget for a campaign.
proteinhunters-generate --target-seq "$TARGET" --binder-length 80 \
  --workflow hallucination --hallucination-steps 2 --model boltz2 \
  --designs 1 --cycles 2 --mpnn-samples 2 --output runs/hallucination
```

The CDR intervals above belong only to that VHH sequence. For another antibody,
supply its own intervals or omit `--cdr-positions` and use ANARCI/HMMER with
`--cdr-definition imgt|kabat|chothia|martin|north`. The framework remains fixed.
For a multimer, repeat `--target-seq` or pass colon-separated full sequences.

The example runner includes full protein, multimer, ligand, DNA/RNA target,
cyclic, antibody, refinement, Gumbel, hallucination and prediction commands:

```sh
python examples/run_proteinhunters.py
python examples/run_proteinhunters.py --dry-run multimer_target
python examples/run_proteinhunters.py --gpu 0 protein_binder
```

The fold binary, weights directory, MPNN paths, featurizer and gradient worker
resolve from the checkout. Explicit flags take precedence over environment
variables and conventional paths. When using a wheel, set
`PROTEINHUNTERS_ROOT=/path/to/checkout` to use its built resources, or pass the
individual paths. See [configuration](docs/configuration.md) and
`proteinhunters-generate --help`.

## Predict and validate

Prediction is a separate command. Use `--role self` for the originating model or
`--role independent` for another model. Provision the selected model's weights
first. The CLI checks the exported sequence, target identities and model role
before refolding; independent execution alone does not establish design quality.

```sh
# Self-refold the synthetic Boltz2 fixture shipped with the repository.
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" \
  proteinhunters-predict --design examples/design --model boltz2 \
  --role self --output runs/refold

# Assess a real accepted export with a different model, after provisioning AF3.
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" \
  proteinhunters-predict --design runs/protein/exports/design-000 \
  --model alphafold3 --role independent --output runs/independent_af3
```

For **antibody exports validated with AF3**, the default is single-sequence
antibody input plus the saved CDR-masked framework template. Antigen MSAs and
other target evidence stay unchanged. New exports retain the antibody type,
CDR ranges and framework provenance. Older exports need `--binder-type antibody`,
`--cdr-positions` and `--framework-template parent.pdb` when that metadata is absent.
A missing framework fails explicitly; `--no-framework-template` opts out.

For antibody finalists, add `--template-free-check` to retain a second apo/bound
prediction under `design-000/template-free/`, with the same sequence and seed.
The primary and secondary conditions have separate metrics and conditioning
records. Confidence alone does not establish CDR or docking accuracy. See the
[matched validation results](docs/antibody-template-choices.md).

The second command needs an accepted export from the generation run. If
`summary.json` reports `accepted: 0`, there is no candidate in `exports/` to
validate. A completed campaign may accept zero designs.

The [target/complex-template benchmark](docs/complex-template-conditioning.md)
compares target MSAs, target-only templates and full complex priors separately
during generation and refolding. Full-complex refolding is an experimental
consistency check; the antibody AF3 default remains a masked framework template.

## Output structure

```text
runs/protein/
├── input.json                     # Original binder and target input
├── configuration.json             # Resolved generation options
├── progress.json                  # Completed design records
├── summary.json                   # Completion, acceptance and export status
├── campaign/
│   ├── 0_design/run_0/
│   │   ├── initial/               # Initial complex fold
│   │   └── cycle-001/
│   │       ├── mpnn/              # Redesign records
│   │       ├── candidate-000/     # Candidate structure, metrics and provenance
│   │       └── cycle.json
│   ├── summary_all_runs.csv
│   ├── high_quality_designs.csv   # Written when candidates pass the filters
│   └── performance.json
└── exports/                       # Present when accepted designs are exported
    └── design-000/
        ├── generated.fasta
        ├── prediction_input.json
        └── configuration.json
```

Rejected candidates remain available for inspection. Failures create
`failure.json` or `export_failure.json`; an export error makes the run incomplete
and the command fail. `standard` retention avoids redundant diagnostic copies;
`--retention debug` keeps extra artifacts. The prediction command writes its own
summary and per-design metrics, including holo/apo results and validation role.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing predictor or gradient worker | Restore native source, build both native targets, then run `proteinhunters-doctor --model MODEL --workflow WORKFLOW` |
| Missing weights or revision mismatch | Use the pinned downloader for that model; preserve conflicting files rather than editing `.source` markers |
| Antibody auto-numbering fails | Install the antibody extra and HMMER, or provide CDR positions for your sequence |
| Antibody checkpoint is missing | Supply ABMPNN or choose `--mpnn-model soluble_mpnn`; setup installs three public MPNN checkpoints |
| NAMPNN input is missing | Configure converted native NAMPNN weights or a Python NAMPNN entrypoint and checkpoint |
| Output directory already exists | Choose a new output directory |
| Run completes with no exports | Check acceptance counts and candidate metrics; completion and acceptance are separate |
| Wheel cannot discover resources | Set `PROTEINHUNTERS_ROOT` or explicit path flags |
| Requested model/workflow is refused | Check the support table and [release limits](docs/release.md); some native routes remain unimplemented |

## Performance and verification

The [2026-11-29 validation record](docs/validation-20261129.json) records 43
successful GPU cases, eight checks using newly compiled native binaries, and
independent AF3 refolding of seven accepted exports. These are execution checks
at a small budget on A100 80 GB hardware. They do not establish binding or
scientific equivalence.

## Measured speed

Recovered development measurements on **one A100 80 GB PCIe**, driver 555.52.04,
CUDA 12.8, one job per card. These historical snapshots predate the latest feature
commit; they are not fresh timings of its motif or multi-target workflows.
Prediction and design-search columns use different workloads. Model accuracy and
binding quality are outside this comparison.

![Historical speed map for all 11 models: warm prediction and PD-L1 gradient search, with lower times faster](docs/assets/speed-map.png)

| Model | Warm prediction, 3 recycles (s) | Warm prediction, 10 recycles (s) | PD-L1 search (ms/step) |
|---|---:|---:|---:|
| `boltz2` | 0.94 | 1.37 | 671 |
| `alphafold3` | 0.82 | 1.19 | 506 |
| `rosettafold3` | 0.85 | 1.21 | 568 |
| `protenix2` | 1.15 | 2.00 | 979 |
| `openbind0` | 0.87 | 1.21 | 507 |
| `chai1` | 0.90 | 1.71 | 1016 |
| `intellifold2` | 2.01 | 4.37 | 2282 |
| `opendde` | 1.86 | 3.36 | 1520 |
| `mol1` | 1.61 | 3.21 | 1313 |
| `esmfold2` | 0.82 | 1.29 | 2050 |
| `esmfold2_fast` | 0.71 | 0.93 | 1296 |

Prediction uses a 94-residue binder and 117-residue target, bucket 256,
200 diffusion steps, mixed precision; each value is a mean of three warm repeats.
Search uses a 120-residue binder, 114-residue PD-L1 target and 1,024 MSA rows;
values are medians over steps 1–124 of a 125-step search. Search includes the
recorded ESMFold2 feature-refresh cost. Startup is excluded from these columns.

### Historical comparisons

| Recorded workload | Reference wall time (s) | Universe wall time (s) | Observed ratio |
|---|---:|---:|---:|
| ProteinHunter cycling, PD-L1 + 20-residue binder | 1,036.2 | 20.0 | 51.8× |
| ProteinHunter cycling, PD-L1 + 120-residue binder | 2,671.3 | 21.7 | 123.1× |
| BoltzDesign1 search, PD-L1, 125 steps | 254.1 | 92.7 | 2.7× |
| JAX ESMFold2 cycling, PD-L1 | 135.5 | 27.9 | 4.9× |

ProteinHunter comparisons use eight cycles and two MPNN samples per cycle.
Apo-fold counts differ: 12 versus 9 for the 20-residue binder, and 27 total
folds versus 16 for the 120-residue binder. Those observed ratios include unequal
work and are **not matched-workload speedup guarantees**. BoltzDesign1 uses
Boltz-1 while Universe uses Boltz2. The JAX whole-run comparison is dominated by
environment-specific startup; the recorded warm-fold ratio is only **1.07×**.
Except for the stated warm-prediction repeats, the comparison rows are single
runs and have no measured run-to-run uncertainty.

The [full benchmark notes](docs/benchmarks.md) retain startup, apo, ligand,
cyclic and workflow-cost tables with workload details and limitations.
[Download the vector speed map](docs/assets/speed-map.svg). Regenerate it from
those tables with `uv run --no-project --with matplotlib python tools/render_speed_map.py`.
New multi-target gradients reopen workers sequentially to limit GPU memory;
these historical resident-worker timings do not represent that added cost.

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

## Attribution and support

The design workflow builds on
[ProteinHunter](https://github.com/yehlincho/Protein-Hunter/tree/beta), while the
native runtime derives from colabfold-cuda at the revision in `upstream.json`.
Universe has its own CLI and model catalog; the original backend scripts and
flags do not transfer directly. See [notices](docs/notices.md) for licensing and
the [release notes](docs/release.md) for capabilities that remain unfinished.

Report problems through [GitHub Issues](https://github.com/yehlincho/ProteinHunters-Universe/issues),
including the command, model, setup method, and relevant failure log.
