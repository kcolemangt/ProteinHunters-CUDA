# Framework MSA comparison: eleven designers, common AF3 validation

**Framework MSA increased mean AF3 ipTM for seven designers and decreased it for
four on this panel.** AF3, RosettaFold3, IntelliFold2 and OpenBind0 improved in
all three contexts, with paired intervals above zero. Other effects were mixed
or uncertain. The evidence supports an optional, model-dependent design input.

This experiment tests whether framework-only binder MSAs improve antibody
PercentX design **for each of the eleven available designer models**. It measures
the resulting sequences under a common AF3 assessment protocol, rather than
comparing the differently calibrated scores of the designers themselves.

The primary endpoint is the change in mean **AF3 ipTM** of run winners selected
before AF3 validation. Binder pLDDT, apo/holo stability and full numerical screen
passes provide additional checks. A positive score change is computational
evidence on this panel, not proof of stronger binding or a universal advantage.

## Results

All **198 campaigns** completed, with **3,168 candidate assessments** and **396 winner-validation folds**. The last count excludes the previously assessed unchanged parent controls.

Mean AF3 ipTM is higher with framework MSA for **7** designers, lower for **4**, and unchanged for **0**. These describe score directions on this panel, not statistically established or universal improvements.

Each arm contains nine run winners. Binder pLDDT is atom-weighted, measured in the complex, on a 0–100 scale. Intervals refer to the paired AF3 ipTM change; screens use all numerical gates, not ipTM alone.

| Designer | AF3 ipTM: no MSA → framework | Paired change [95% interval] | AF3 binder pLDDT: no MSA → framework | AF3 screens: no MSA → framework |
|---|---:|---:|---:|---:|
| alphafold3 (same-model check) | 0.363 → 0.547 | +0.184 [+0.033, +0.334] | 78.1 → 83.4 | 0/9 → 1/9 |
| boltz2 | 0.334 → 0.241 | -0.093 [-0.317, +0.050] | 79.9 → 79.1 | 0/9 → 0/9 |
| rosettafold3 | 0.281 → 0.515 | +0.234 [+0.110, +0.378] | 76.0 → 81.1 | 0/9 → 0/9 |
| opendde | 0.477 → 0.519 | +0.041 [-0.120, +0.199] | 81.2 → 81.1 | 0/9 → 0/9 |
| protenix2 | 0.218 → 0.377 | +0.159 [-0.015, +0.441] | 74.4 → 81.0 | 0/9 → 2/9 |
| intellifold2 | 0.300 → 0.579 | +0.279 [+0.116, +0.425] | 79.2 → 83.5 | 1/9 → 2/9 |
| openbind0 | 0.272 → 0.441 | +0.170 [+0.054, +0.331] | 76.0 → 83.1 | 0/9 → 1/9 |
| mol1 | 0.436 → 0.401 | -0.035 [-0.194, +0.133] | 81.0 → 79.7 | 0/9 → 0/9 |
| chai1 | 0.320 → 0.310 | -0.010 [-0.152, +0.135] | 78.4 → 79.6 | 0/9 → 0/9 |
| esmfold2 | 0.251 → 0.244 | -0.007 [-0.132, +0.093] | 80.3 → 81.9 | 0/9 → 0/9 |
| esmfold2_fast | 0.324 → 0.342 | +0.018 [-0.254, +0.272] | 82.1 → 81.3 | 1/9 → 0/9 |

### Target-specific changes

Paired mean AF3 ipTM change (framework minus no binder MSA). Each cell uses three matched seeds.

| Designer | Example VHH / PD-L1 | 1RI8 VHH / lysozyme | 5JYL scFv / P-cadherin |
|---|---:|---:|---:|
| alphafold3 | +0.198 | +0.194 | +0.159 |
| boltz2 | -0.291 | +0.035 | -0.023 |
| rosettafold3 | +0.293 | +0.199 | +0.210 |
| opendde | -0.082 | +0.092 | +0.114 |
| protenix2 | +0.450 | +0.035 | -0.008 |
| intellifold2 | +0.275 | +0.192 | +0.369 |
| openbind0 | +0.091 | +0.294 | +0.125 |
| mol1 | +0.007 | -0.121 | +0.008 |
| chai1 | -0.122 | +0.130 | -0.037 |
| esmfold2 | -0.118 | +0.048 | +0.050 |
| esmfold2_fast | -0.254 | +0.070 | +0.237 |

![Common AF3 validation across all eleven designers](assets/all-designer-framework-msa.png)

[Per-seed results and provenance](all-designer-framework-msa-20261130.json) · [Vector figure](assets/all-designer-framework-msa.svg).

## Matched design and assessment protocol

- Designers: `alphafold3`, `boltz2`, `rosettafold3`, `opendde`, `protenix2`,
  `intellifold2`, `openbind0`, `mol1`, `chai1`, `esmfold2`, `esmfold2_fast`.
- Contexts: the bundled VHH/PD-L1 example, 1RI8 VHH/lysozyme, and
  5JYL scFv/P-cadherin. PD-L1 is an unvalidated starting binder/target pairing;
  the other two originate from experimental complexes.
- Two design conditions: no binder MSA, or framework-only binder MSA. The
  antigen MSA and all target components stay identical between conditions.
- Seeds: 7, 11 and 53; all CDR positions mutable, with fixed framework, linker
  and terminal identities. scFv design includes all six CDRs.
- Eight cycles and two native ABMPNN samples per cycle, one design per run:
  **198 campaigns and 3,168 candidate assessments**, including duplicates and
  cached predictions. All public filters remain unchanged.
- Full ESMFold2 uses **exact precision in both arms**, following its documented
  fast-mode MSA failure. The other designers use native default fast precision.

Framework alignments contain no homolog CDR residues. The complete query is
refreshed for every candidate; unchanged homolog rows, gapped homolog CDRs and
protected sequence identities are checked against retained prediction inputs.
No structural templates are supplied. For scFvs, domain homologs remain unpaired
and are interleaved rather than inventing a VH/VL pairing. Alignment construction
and the ten-control folding benchmark are documented in the
[preceding study](antibody-msa.md).

Each run winner is chosen using highest **design-model ipTM**, before assessment,
including winners that failed the designer's acceptance gates. AF3 receives the
**same framework-only binder and target MSA information for both design arms**,
using seed 111, three recycles, 200 diffusion steps and one sample. Every winner
gets separate apo and antigen-bound predictions. Each query is its own selected
design sequence; the non-query evidence stays the same. Differences therefore
do not come from supplying an MSA only to one validation arm.

AF3-designed winners receive **same-model reassessment**. For the other ten
designers, AF3 is a different predictor from the optimization model. AF3 is not
an experimentally independent measurement, and this study does not establish a
general designer ranking independent of the chosen assessor.

The matching AF3 and Boltz2 campaigns from the preceding study are reused; their
sequences, budgets, target inputs, source digest and AF3 validation protocol match.
The other nine designers are newly run. The public JSON identifies reused models
and verifies a common AF3 binary and checkpoint identity from the actual retained
native prediction records.
The collector also checks every retained ABMPNN call: identical checkpoint,
two samples, temperature 0.1, matched seed, fixed non-CDR positions and the
unchanged default residue exclusions (C throughout; P additionally in cycle one).

## Interpreting the comparison

Each designer has **nine matched seed/context pairs**. Means weight the three
contexts equally. Confidence intervals use 10,000 hierarchical bootstrap
replicates with RNG seed 111: resample contexts, then matched seed pairs within
each sampled context. Three
contexts provide limited evidence about generalization, even when an interval
excludes zero. The candidate assessments are not independent biological samples.

Full numerical screening uses the existing thresholds: ipTM >0.8, complex
pLDDT >0.8, apo binder pLDDT >0.8, binder apo/holo Cα RMSD <2.5 Å, Rg ≤20 Å,
and alanine fraction ≤0.2. Original generation acceptance labels are preserved.
An AF3 screen pass does not retroactively make a rejected candidate an accepted
generation export, nor does it establish binding.

The preceding parent controls are important: native AF3 passed the unchanged
1RI8/lysozyme pair but gave low docking confidence to the unchanged 5JYL
scFv/P-cadherin pair despite good folding confidence. Consequently failed scFv
design screens cannot be interpreted as evidence of nonbinding. Framework
folding, CDR quality, docking and affinity are distinct questions.

## Reproduce

Requires the native model checkpoints, native ABMPNN, the antibody preparation
extra/HMMER and the shared MSA cache or provider. Preparation freezes the
sequences and alignments once; it does not search every changing design.

```sh
python -m tools.prepare_antibody_msa --with-design-fixtures \
  --msa-cache /shared/proteinhunters/msa --output runs/panel
mkdir -p runs/all-designers
cp runs/panel/design-fixtures.json runs/all-designers/fixtures.json

# Choose free physical GPUs. Separate processes share one per-model work queue.
python -m tools.run_framework_msa_sweep --fixtures runs/all-designers/fixtures.json \
  --gpu 0 --output runs/all-designers
# Optionally run the same command on another free GPU, with the same output path.

python -m tools.report_all_designer_msa --artifacts runs/all-designers \
  --output runs/all-designers/final-report.json
```

The default queue includes all eleven models. Per-model locks prevent duplicate
work across workers; completed stages are reused. Failed models remain explicit
and do not stop other models. The report refuses incomplete comparisons unless
`--allow-partial` is explicitly requested; partial reports are not published as
the complete study. When reusing matching earlier AF3/Boltz2 host artifacts,
pass `--previous` to the collector and run the remaining models explicitly.

As in the preceding study, the public MSA provider's default database is mutable.
Exact alignment reproduction requires the frozen run inputs or the recorded
cache. Binary/checkpoint hashes, query sequences, per-seed results and the package
source digest are retained with the results. Model parameters are not distributed
in this repository.
