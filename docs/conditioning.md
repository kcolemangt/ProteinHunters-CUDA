# Motif scaffolding, target objectives and shared MSAs

These interfaces apply to protein binders across all 11 catalogued native models.
They share portable requirements and coordinate checks rather than depending on
Boltz-specific input fields. Model modality gates still apply: ESMFold2 accepts
protein targets, and Gumbel is available only on its listed models.

## What conditioning means

| Workflow | How requirements affect design |
|---|---|
| Hallucination | Motif identities are fixed; native sequence gradients include motif distance intervals, requested contacts/pockets and each dual/bispecific antigen interface. MPNN candidates are subsequently refolded and checked. |
| PercentX / Gumbel | Motif identities are fixed during initialization and MPNN redesign. Refolded candidates are ranked with structural violation penalties and must pass all coordinate checks. These workflows do not add differentiable restraints to the predictor. |
| Independent prediction | Refolds every saved antigen context without design restraints, then repeats the saved coordinate checks and conservative scoring. |

Distance losses use the model's native distogram bins and representative atoms.
A contact group maximizes allowed-distance probability; a pocket group chooses
any binder residue for each requested target residue. The loss is the negative
log of the symmetric probability, with an exact subgradient for the chosen pair.
It is a soft optimization objective. Acceptance separately uses actual heavy-atom
distances and aligned motif backbone RMSD. Neither establishes biological binding.

## Motif scaffolding

Try `python examples/run_proteinhunters.py --dry-run motif_scaffold` for a complete
command using the shipped illustrative predicted reference. The runner also has
`dual_target` (OpenBind-0) and `bispecific` (Chai-1) examples. The reference is not an
experimentally validated motif or binder.

Provide a PDB or mmCIF reference, its chain, and selected **one-based sequence
positions**. Positions refer to residue order in the chain, not author numbering.
Reference residues must be canonical amino acids with N/CA/C and CB (CA for glycine).

```sh
proteinhunters-generate --model boltz2 --workflow hallucination \
  --target-seq TARGET_SEQUENCE --binder-length 64 \
  --motif-structure reference.cif --motif-chain A \
  --motif-residues 5-7,18-20 --motif-positions 10-12,35-37 \
  --motif-rmsd-threshold 2.0 --motif-distance-tolerance 1.5 \
  --gpu 0 --output runs/motif
```

Replace `TARGET_SEQUENCE` with a real protein sequence. Omitting
`--motif-positions` maps to the same binder positions as the reference selection.
The two selections must contain the same number of residues. At least one binder
position must remain mutable. Conflicting antibody framework identities are
refused. The fixed identities survive both optimization and MPNN sampling.

The default motif RMSD gate is 2 Å after a proper rotation/translation alignment
of the selected N/CA/C atoms. Distance intervals default to ±1.5 Å around reference
representative-atom distances for motif pairs separated by at least three sequence
positions. Long distances saturate the native distogram range; the coordinate
RMSD gate still checks the full reference geometry. Small or locally contiguous
motifs therefore provide fewer independent distance constraints.

This is sequence optimization with distance conditioning and final geometry
gates. It does not transplant reference coordinates into the predictor, preserve
a motif's absolute pose relative to a target, or implement diffusion scaffolding.
The exported requirements embed identities, coordinates and the reference digest,
so later assessment does not need the original reference file.

## Contacts and pockets

```sh
proteinhunters-generate --model openbind0 --workflow hallucination \
  --target-seq TARGET_SEQUENCE --binder-length 64 \
  --contact 'A:14,B:40@8' --pocket 'B:40,95-97@8' \
  --restraint-weight 1.0 --gpu 0 --output runs/pocket
```

A contact requires binder A residue 14 to be within 8 Å of target B residue 40.
For a pocket, **every listed target residue** must contact at least one binder
residue within the threshold. Flags are repeatable. All positions are one-based
sequence positions. Missing chains, invalid positions and malformed distances
fail validation. Atom-level raw model constraints and these portable flags are
separate interfaces; use the portable flags for multiple target contexts.

## Dual-target and bispecific objectives

```sh
proteinhunters-generate --model chai1 --workflow hallucination \
  --target-seq FIRST_TARGET --target-seq SECOND_TARGET --binder-length 64 \
  --target-objective bispecific --interface-distance 8 \
  --pocket 'B:40@8' --pocket 'C:10@8' \
  --msa-mode auto --msa-cache /shared/proteinhunters/msa \
  --gpu 0 --output runs/bispecific
```

- `joint` is the default: one binder in one complex with all target chains.
- `dual` optimizes the same binder against each antigen group independently.
- `bispecific` evaluates those independent contexts **and** the joint complex.

By default, each target chain is one antigen. For a multichain first antigen and a
second antigen, use `--target-groups 'B+C,D'`. Groups must partition every target
chain exactly once and contain at least two antigens. A context that would remove
an explicit bond endpoint is refused.

Hallucination minimizes the maximum context loss, using the average derivative
at exact ties. Each antigen has its own interface distance loss, including in the
joint complex. Candidate ranking uses the worst context's ipTM minus structural
violation penalties. Acceptance requires every context's confidence and geometry
gates, including a real binder contact to each antigen group. In the joint
bispecific context, the minimum antigen-specific ipTM is used; a high score for
one interface cannot conceal a low score for another. Within a multichain antigen,
the strongest binder–subunit ipTM defines that antigen's interface confidence.

The default interface threshold is 8 Å. These are computational feasibility
checks, not proof of simultaneous engagement, steric accessibility in vivo or
specificity. Targets can move during prediction. This implementation designs one
binder chain with multiple target contexts; it does not assemble separate antibody
arms or optimize an explicit molecular linker. Multi-target gradient contexts run sequentially, reopening a worker per evaluation
to bound GPU model/activation memory. This adds startup time. It preserves the
MSA depth and objective; each single context must still fit the selected GPU.

## Automatic MSA search and a shared cache

`--msa-mode auto` is the default. Generation preserves supplied inline alignments
and checks the shared cache for missing protein target alignments. On a cache
miss it prints a notice to `stderr` (sequence length and server URL, never the
sequence) and sends the target sequence to the configured provider, which
defaults to ColabFold (`https://api.colabfold.com`). Use `--msa-mode single` to
skip searches, `--msa-mode cache-only` (or `--offline` / `PROTEINHUNTERS_OFFLINE=1`)
to allow only cached or inline target alignments and fail closed before any
remote upload, or `--msa-mode search` to replace target unpaired alignments.
The binder sequence stays out of target MSA searches. Alignments are unpaired
across independent target chains.

```sh
proteinhunters-generate --input targets.json --model esmfold2 --exact \
  --msa-mode auto --msa-cache /shared/proteinhunters/msa \
  --msa-server https://api.colabfold.com \
  --msa-database-id colabfold-current --gpu 0 --output runs/msa
```

The default cache is `~/.cache/proteinhunters/msa`. Cache keys include the normalized
query, provider URL, database identity and search method version, and are shared
across models and runs. Entries validate query identity, alignment lengths and
SHA-256. Per-key file locks prevent concurrent duplicate requests on filesystems
with working POSIX locks; atomic replacement prevents partial entries. A valid
cache hit needs neither a running search binary nor network access. Invalid
entries are refetched, and provider failures fail the run rather than silently
substituting single-sequence input. The default provider is a remote service;
queries are sent only when a selected search mode needs a cache miss or refresh.

Use `--msa-refresh` to bypass existing entries. Change `--msa-database-id` when the
provider database changes; an unversioned remote database cannot be detected
implicitly. Native model row limits still apply, and feature preparation records
alignment trimming. Search provenance is saved in `msa.json`, and the resolved
alignments are frozen into `input.json` and exported target specifications.

The [VHH control audit](vhh-controls.md) found inaccurate full-ESMFold2 structures
with supplied MSAs in native fast mode. `--exact` recovered both experimental
VHH frameworks to about 0.52 Å RMSD on those controls. Use that precision for
full ESMFold2 with MSAs while the fast-path issue remains unresolved.
ESMFold2-fast is a separate model and did not show this failure. Target-only
search during generation does not supply an MSA for a changing binder.

## Reproduce execution checks

`tools/qualify_restraints.py` checks nonzero restraint-only sequence gradients
against directional finite differences on each model. The CUDA logit-level test
is built as `build/grad/test_distance_restraints`. The feature validator runs
PercentX plus dual/bispecific hallucination with two cycles and two MPNN samples:

```sh
python -m tools.validate_objectives --gpu 0 --output runs/conditioning-check
```

It uses the shipped predicted reference and PD-L1/IL-17RA fixture by default and
saves its input and portable requirements. Paths can be overridden for a matching
qualification fixture. Its fixed selection is reference positions
`5-7,18-20`, contact `A:14,B:40@8`, and pockets `B:40,95@8` and `C:10@8`.
This tool tests execution and constraint gates at a small budget; a completed case
with zero accepted candidates is reported honestly. Qualification does not prove
high-quality scaffolds, antigen binding or model-to-model scientific equivalence.
