# VHH controls across all eleven predictors

The subsequent [framework-only MSA study](antibody-msa.md) extends these checks
to ten experimental VHH/scFv constructs, reassesses four earlier designs and
compares matched CDR design campaigns. This page retains the initial audit.

**Low framework confidence is not confined to redesigned VHHs.** The unchanged
example parent also scores poorly in several query-only predictors. Supplying
MSAs restores high framework confidence and accurate experimental-control folds
in AF3 and several related models. Stock upstream AF3 reproduces this dependence.
The parent’s low query-only AF3 score does not establish an unstable framework.

One implementation limitation remains: **native full ESMFold2 with supplied MSAs
fails these structural controls in fast mode.** `--exact` restores their folds.
The kernel-level cause is unresolved. ESMFold2-fast is a separate model and
passed these controls.

## Framework confidence

Mean framework Cα pLDDT, on the original 0–100 scale. Each cell is
**query-only → with MSA**, using three recycles, seed 111, no templates and native
default fast precision. Parent means the trimmed 128-residue example domain.
Experimental controls are the VHH domains from
[1RI8 chain A](https://www.rcsb.org/structure/1RI8) and
[3K1K chain D](https://www.rcsb.org/structure/3K1K).

| Native model | Parent VHH | Experimental 1RI8 | Experimental 3K1K |
|---|---:|---:|---:|
| `alphafold3` | 34.7 → 95.5 | 59.1 → 95.8 | 62.8 → 97.7 |
| `boltz2` | 96.7 → 97.2 | 94.0 → 95.5 | 96.8 → 96.8 |
| `chai1` | 95.9 → 94.6 | 95.3 → 95.1 | 97.4 → 97.5 |
| `esmfold2` | 88.5 → **35.7** | 89.1 → **32.4** | 94.2 → **31.5** |
| `esmfold2_fast` | 90.6 → 90.6 | 89.8 → 89.8 | 94.1 → 94.1 |
| `intellifold2` | 35.9 → 96.1 | 59.2 → 95.7 | 91.3 → 97.9 |
| `mol1` | 97.7 → 97.8 | 96.5 → 94.5 | 97.6 → 96.7 |
| `openbind0` | 36.4 → 95.1 | 53.0 → 95.8 | 54.1 → 97.7 |
| `opendde` | 92.6 → 95.1 | 92.9 → 94.8 | 93.6 → 95.5 |
| `protenix2` | 42.0 → 96.7 | 67.7 → 96.0 | 79.8 → 97.9 |
| `rosettafold3` | 68.4 → 90.1 | 84.3 → 88.7 | 76.1 → 91.6 |

Full ESMFold2 **with MSA and `--exact`** gives framework pLDDT **87.9, 87.7
and 90.6**, respectively. ESMFold2-fast MSA results are unchanged here; its
architecture disables the MSA module, as described in the
[Biohub paper](https://biohub.ai/papers/esm_protein.pdf).

Confidence is not calibrated across models. The following independently aligned
**framework Cα RMSDs in Å** provide an accuracy check, in the order
**1RI8 / 3K1K**. Only experimentally resolved matched positions are scored.
Experimental coordinates were never supplied as predictor templates.

| Native model | Query-only RMSD | With-MSA RMSD |
|---|---:|---:|
| `alphafold3` | 8.03 / 3.63 | 0.55 / 0.46 |
| `boltz2` | 0.74 / 0.50 | 0.72 / 0.49 |
| `chai1` | 0.61 / 0.54 | 0.56 / 0.54 |
| `esmfold2` | 0.55 / 0.51 | **14.02 / 16.63** |
| `esmfold2_fast` | 0.45 / 0.48 | 0.45 / 0.48 |
| `intellifold2` | 5.53 / 1.06 | 0.70 / 0.50 |
| `mol1` | 0.46 / 0.44 | 0.48 / 0.44 |
| `openbind0` | 6.23 / 9.42 | 0.54 / 0.53 |
| `opendde` | 0.41 / 0.80 | 0.69 / 0.42 |
| `protenix2` | 5.85 / 4.84 | 0.56 / 0.54 |
| `rosettafold3` | 1.30 / 9.67 | 0.51 / 0.48 |

With MSA and exact precision, full ESMFold2 framework RMSDs recover to
**0.52 / 0.52 Å**. Fast failures also occur after removing A3M insertion letters;
reducing depth did not consistently restore accuracy. This is a structural
failure, not merely confidence calibration. The deletion transform agrees with
[Biohub’s input preparation](https://github.com/Biohub/esm/blob/main/esm/models/esmfold2/prepare_input.py)
and its π/2 convention. No speculative encoding or sampler fix was applied.

## Parent versus redesigned sequences

The full 137-residue example has an ANARCI domain at zero-based `[1:129]`, with
91 framework and 37 CDR positions. Leading methionine and trailing `LEHHHHHH`
are excluded from framework statistics. Removing these extensions does not
rescue query-only AF3: framework confidence is 35.6 for the full parent and
34.7 for the trimmed domain.

The two tested redesigns reuse the parent’s region mask: their framework
identities and sequence lengths are unchanged. A redesign can score **higher**
than the parent: the Boltz2 100%/seed-7 pilot winner has native AF3 framework
pLDDT 91.7 alone, versus the parent’s 35.6. Its query-only AF3 complex interface
confidence is nevertheless only ipTM 0.062. Framework folding, CDR confidence
and antigen docking must be assessed separately.

The parent’s query-only AF3 framework pLDDT rises to 51.4 with PD-L1; the example
is not a validated VHH–PD-L1 ground truth. The genuine 1RI8 control was also
assessed with its cognate lysozyme. All regional apo/holo results, CDR1/2/3 scores
and both selected redesigns are in the [JSON record](vhh-controls-20261129.json).

The [CDR PercentX pilot](cdr-percentx.md) used native AF3 **without MSAs** for
independent screening. Its scores remain the recorded results, but that setting
also fails known positive controls. Failed screens cannot establish intrinsically
misfolded designs or a best masking percentage. The 40 winners have not been
reassessed with MSAs here. No binding claim follows from confidence alone.

## Upstream AF3 cross-check

The stock Google DeepMind AF3 CLI ran from source commit
`5e23d45bff3a4c1993516ead2ec848cb42d64c1a`, with existing authorized parameters,
three recycles and one diffusion sample at seed 111. Imported model source and
C++ extension paths and SHA-256 hashes are recorded. These checks used the stock
inference graph, not the native CUDA binary.

| Upstream AF3 control | Query-only framework pLDDT | With-MSA framework pLDDT |
|---|---:|---:|
| Trimmed parent VHH | 35.0 | 95.9 |
| Experimental 1RI8 | 60.9 | 95.8 |
| Experimental 3K1K | 59.7 | 97.7 |

With MSAs, upstream framework RMSDs are 0.58 Å for 1RI8 and 0.55 Å for 3K1K.
Query-only lysozyme scores poorly too (whole Cα pLDDT 35.8), rising to 98.3
with MSA. This supports an input-information explanation on these AF3 controls;
it does not establish complete numerical parity between implementations.
Native AF3 trials with ten recycles, exact precision and three alternative
sampler schedule/update combinations did not rescue its low query-only parent
confidence. Defaults were not changed on the basis of these diagnostics.

## Scope and reproducibility

**415 predictions completed:** 319 native query-only predictions, 55 native
with-MSA predictions, five full-ESMFold2 exact/MSA checks, ten ESMFold2 MSA-depth
or insertion-removal checks, twelve native AF3 sampler diagnostics and fourteen
upstream AF3 checks. Completion means assessable output, not a quality pass.

The initial matrix includes 13 cases per model in fast/three-recycle mode and
eight apo cases per model in fast/ten-recycle and exact/three-recycle modes.
Inputs include full and trimmed parent, two unchanged pilot redesigns,
experimental VHHs, lysozyme and PD-L1. The MSA follow-up covers five fixed apo
controls. First 1,024 search rows were retained identically across predictors;
native model-specific subsampling still applies. Provider identities, row counts,
alignment hashes, binary/weight hashes and package source digest are in the JSON.
The remote provider’s default database is not immutable.

These are two known experimental VHHs and one example scaffold at one seed,
with possible training overlap. This is an implementation and input-sensitivity
audit, not a held-out benchmark, a universal ranking or binding validation.
Region RMSDs use separate alignments: the CDR RMSD does not measure loop
placement after framework-only alignment.

The frozen [fixtures](../examples/vhh-controls.json) include sequences, region
indices and assessment-only experimental CA coordinates. ANARCI numbering is
frozen; inference requires no renumbering. For 1RI8, 124 of 125 domain Cα sites
are experimentally resolved; all 115 are resolved for 3K1K.

```sh
# Requires native predictors and separately obtained model weights.
python -m tools.audit_vhh_controls --fixtures examples/vhh-controls.json \
  --gpu 0 --output runs/vhh-query

# Search these fixed controls, sharing the cache across all models.
python -m tools.audit_vhh_controls --fixtures examples/vhh-controls.json \
  --controls example-parent-domain-apo,lysozyme-apo,experimental-1ri8-apo,experimental-3k1k-apo,pdl1-apo \
  --msa-auto --msa-max-rows 1024 --protocols fast3 \
  --gpu 0 --output runs/vhh-msa

# Tested precision workaround, without repairing the fast path.
python -m tools.audit_vhh_controls --fixtures runs/vhh-msa/fixtures.json \
  --models esmfold2 --protocols exact3 --gpu 0 --output runs/vhh-ef2-exact
```

Production prediction and generation commands also accept `--exact`.
Generation’s automatic MSA search searches **targets**, never changing binders;
the audit searches **fixed control sequences**. A target MSA alone is not the
same intervention as the apo VHH MSA tested here. No production MSA default
changed. `tools/report_vhh_controls.py` aggregates the retained validation-host
artifact layout. Weights and large raw alignments are not shipped.
