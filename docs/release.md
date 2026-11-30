# Release scope and validation

Version `0.1.0a1` is an experimental alpha. The package provides native prediction,
PercentX generation, Gumbel initialization, hallucination, iterative MPNN redesign,
quality filtering, and independent prediction of exported designs. Passing a
workflow check establishes execution; it does not establish experimental binding
or scientific equivalence to another implementation.

The [2026-11-29 validation record](validation-20261129.json) captures the tested
source hash, environment, case list, skips and scope. The final model/workflow
matrix passed 43 cases. Eight additional checks used predictors and gradient
workers compiled from the bundled source, running from a core-only wheel
environment with newly converted public MPNN checkpoints. AF3 independently
refolded seven accepted exports, including nucleic binders. These are execution
checks at a small budget, not a comparison of binder quality.

The [conditioning validation record](validation-conditioning-20261129.json)
covers motif scaffolding, contacts/pockets, dual/bispecific objectives and shared
target MSA search. Restraint-only sequence gradients were checked numerically on
all 11 models. The combined GPU checks preserve rejected candidates and the
initial IntelliFold2 memory failure; the final implementation evaluates gradient
contexts sequentially. Its all-model bispecific rerun retains the full target
alignments. The conditioning snapshot passed 642 tests with five opt-in harness skips;
the core-only wheel and Python 3.9 floor each pass 611 tests with 36 explicit
optional-dependency/harness skips. These checks do not establish useful binding
or scaffolding quality.

The [CDR PercentX pilot](cdr-percentx.md) adds 40 matched-seed antibody-design
runs and independent AF3 assessment, with source scores, rejected outcomes and
accepted-export follow-up kept separate. Higher masking increased substitutions
and average design-model confidence; no assessed candidate passed the independent
AF3 screen. Seven benchmark-reporting tests bring the full suite to 649 passing
checks with five harness skips. The [restored speed map](../README.md#measured-speed)
uses historical measurements and does not describe the current multi-target path.

## Installation and source identity

The source distribution includes the native source, its original license, an
original Git commit object, and a checksum in `upstream.json`. Setup reconstructs
the exact pinned shallow checkout offline and verifies the complete source tree.
It refuses corrupted exports and preserves existing local modifications. No
private repository credentials are needed for this path.

`uv.lock` records the core and optional Python dependency resolutions. Use
`uv sync --locked --extra test` for a reproducible core environment. Model weights
and MPNN checkpoints remain external under their upstream terms. Core Python
installation does not install CUDA, a driver, HMMER or PyTorch. The optional Torch
MPNN environment has its own setup procedure.
Its setup now converts the three public checkpoints and the periodic table into
checksum-verified native blobs. With that backend available, inference requires
neither Torch nor unused Python checkpoint files. ABMPNN and NAMPNN weights are
separate prerequisites and are never replaced by another checkpoint family.

The wheel contains the Python package and commands. Use a source checkout/archive
for the native build and set `PROTEINHUNTERS_ROOT` when using those paths from an
installed wheel. Run `proteinhunters-doctor` before starting a campaign.

## Integrated capabilities

| Capability | Coverage |
|---|---|
| Prediction and PercentX | All 11 catalogued models |
| Hallucination | All 11 models; model-specific native gradient workers |
| Gumbel | AF3, Boltz2, RF3, OpenDDE, Protenix2, IntelliFold2, OpenBind0, Mol1 |
| Cyclic relative positional encoding | AF3, Boltz2, OpenDDE, Protenix2, IntelliFold2, OpenBind0 |
| Explicit polymer bonds in prediction | Boltz2, Protenix2, OpenDDE |
| Explicit bonded hallucination | Boltz2, Mol1, OpenDDE, Protenix2 |
| Antibody CDR selection | Explicit intervals or optional ANARCI/HMMER; five CDR definitions |
| Motif, contact and pocket requirements | All 11 models for protein binders; native gradient conditioning in hallucination, coordinate gates in all generation workflows |
| Dual / bispecific objectives | Independent antigen contexts; bispecific also checks the joint complex and every joint interface |
| Automatic target MSA search | Opt-in native search with validated, locked shared cache; target unpaired alignments only |
| DNA/RNA binders | Native NAMPNN or a separately configured Python NAMPNN backend |

`proteinhunters-doctor --list-models` reads workflow gates from the implementation.
Changing relative positional encoding and declaring a chemical bond are separate
mechanisms and have separate qualification gates. Neither demonstrates binding.
An OpenBind0 checkpoint is not an alias for the original OpenFold3 implementation.

See the [conditioning guide](conditioning.md) for exact semantics, command examples,
MSA privacy/cache behavior and computational limits.

## Remaining capability boundaries

These requests are refused with an explanation:

- Gumbel initialization through Chai1, ESMFold2 or ESMFold2-Fast.
- Modified residues in generation.
- Updating binder templates, paired MSAs or multi-row binder alignments during
  sequence design. Target templates have their own supported route.
- Explicit bonded inputs in cycling workflows, or cyclic encoding on an
  unqualified scoring model, including a model selected through cycle rotation.
- Non-protein ESMFold2 targets and unconditional generation.

Implementing these requires model-specific native work and conditioning tests;
removing the guards would allow unconditioned or scientifically different runs.
This alpha retains those guards. Scientific qualification still needs campaigns
over varied targets and seeds, matched prediction budgets, and independent
assessment. Wet-lab validation remains external to software execution checks.

## Reproducing checks

```sh
uv sync --locked --extra test
uv run --locked python -m pytest -q -rs
uv run --locked ruff check src tests tools
uv run --locked ruff format --check src tests tools
uv build
```

Add `--extra antibody` and install HMMER to exercise automatic antibody numbering.
The `crossref` extra enables live AbNumber comparisons. Perturbation harness
checks run in their selected CI modes and otherwise report explicit skips.

With compiled binaries and the required checkpoints:

```sh
python tools/validate_gpu.py --gpu 0 --extended --output runs/release-gpu
```

The default matrix has 30 integrated model/workflow cases. Extended mode adds
six cyclic models and seven Boltz2 modality cases. All generation cases use one
design, two redesign cycles, two MPNN samples and the public acceptance filters;
hallucination checks take two optimization steps. This is a smoke-test budget.
Every run retains its summary and logs, including failed cases and rejected
candidates. Unsupported matrix combinations are excluded explicitly, never counted
as passing. The JSON report records source identity, commands and execution status.

Use a free GPU explicitly. The validator runs sequentially and terminates only
process groups it creates on interruption or timeout. It never selects or stops
other users' jobs. No command in this procedure pushes commits or publishes a package.
