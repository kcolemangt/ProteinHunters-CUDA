# Framework templates during antibody design: paired nine-model comparison

**Framework templates produced modest, model-dependent gains on this panel.**
Mean primary AF3 ipTM increased for seven of nine designers, but ipTM >0.7
winners changed only from 11 to 12 of 81 per arm; ipSAE >0.6 stayed at 10,
and full numerical AF3 screens stayed at one. Protenix2 showed the clearest
positive paired effect. These results support keeping the option model-dependent.
Only Protenix2's primary paired 95% interval was entirely above zero; every
secondary interval included zero.

The current [antibody PercentX default](framework-template.md) uses single-sequence
input with a framework template. Benchmark controls explicitly request
`--no-framework-template`; the measured results here remain unchanged.

The [follow-up AF3 validation ablation](antibody-template-choices.md) separately
compares pure single-sequence AF3 against template-assisted AF3 on identical
queries, with antibody MSA off in both. It distinguishes the design-stage result
here from the effect of templates during validation.

This experiment asks whether adding framework coordinates during CDR redesign
improves the resulting sequences. The preceding
[framework-template implementation audit](framework-template.md) established
that nine native backends read the masked coordinates, and ran two design pilots.
Feature consumption and successful execution alone do not establish better designs.

## Results

All **162 campaigns** completed, with **2,592 candidate assessments**, **648 AF3 winner-validation folds** and **12 parent-control folds**.

### Primary: AF3 framework MSA, no template

Mean ipTM is higher for **7** designers, lower for **2**, and unchanged for **0**. These are descriptive directions on this panel.

Across the 81 winners per arm: ipTM >0.7 **11 → 12**; ipSAE >0.6 **10 → 10**; full numerical AF3 screens **1 → 1**.

| Designer | AF3 ipTM: no template → template | Paired change [95% interval] | ipTM >0.7 | ipSAE >0.6 | Bound binder pLDDT, 0–100 |
|---|---:|---:|---:|---:|---:|
| alphafold3 | 0.363 → 0.435 | +0.073 [-0.1109, +0.2445] | 2/9 → 3/9 | 1/9 → 3/9 | 78.1 → 81.6 |
| boltz2 | 0.334 → 0.436 | +0.102 [-0.0005, +0.2821] | 2/9 → 3/9 | 2/9 → 3/9 | 79.9 → 81.8 |
| rosettafold3 | 0.281 → 0.320 | +0.039 [-0.0590, +0.1375] | 0/9 → 0/9 | 0/9 → 0/9 | 76.0 → 78.7 |
| opendde | 0.477 → 0.425 | -0.053 [-0.1362, +0.0645] | 3/9 → 1/9 | 3/9 → 0/9 | 81.2 → 81.2 |
| protenix2 | 0.218 → 0.431 | +0.214 [+0.0699, +0.3965] | 0/9 → 3/9 | 0/9 → 2/9 | 74.4 → 82.0 |
| intellifold2 | 0.300 → 0.266 | -0.034 [-0.2784, +0.1350] | 1/9 → 0/9 | 1/9 → 0/9 | 79.2 → 76.8 |
| openbind0 | 0.272 → 0.296 | +0.025 [-0.2446, +0.2491] | 1/9 → 0/9 | 1/9 → 0/9 | 76.0 → 81.7 |
| mol1 | 0.436 → 0.499 | +0.063 [-0.1731, +0.2659] | 2/9 → 2/9 | 2/9 → 2/9 | 81.0 → 82.3 |
| chai1 | 0.320 → 0.331 | +0.011 [-0.0914, +0.1367] | 0/9 → 0/9 | 0/9 → 0/9 | 78.4 → 78.4 |

### Secondary: AF3 antibody single sequence with common framework template

Mean ipTM is higher for **6** designers, lower for **3**, and unchanged for **0**. These are descriptive directions on this panel.

Across the 81 winners per arm: ipTM >0.7 **9 → 8**; ipSAE >0.6 **7 → 6**; full numerical AF3 screens **0 → 0**.

| Designer | AF3 ipTM: no template → template | Paired change [95% interval] | ipTM >0.7 | ipSAE >0.6 | Bound binder pLDDT, 0–100 |
|---|---:|---:|---:|---:|---:|
| alphafold3 | 0.318 → 0.501 | +0.183 [-0.0357, +0.4016] | 1/9 → 4/9 | 0/9 → 2/9 | 77.5 → 82.7 |
| boltz2 | 0.307 → 0.314 | +0.007 [-0.1179, +0.1110] | 2/9 → 0/9 | 2/9 → 0/9 | 79.5 → 80.4 |
| rosettafold3 | 0.308 → 0.415 | +0.107 [-0.0343, +0.2696] | 0/9 → 0/9 | 0/9 → 0/9 | 75.3 → 79.1 |
| opendde | 0.358 → 0.424 | +0.066 [-0.0065, +0.1577] | 2/9 → 2/9 | 2/9 → 2/9 | 79.4 → 81.8 |
| protenix2 | 0.211 → 0.285 | +0.074 [-0.0108, +0.1725] | 0/9 → 0/9 | 0/9 → 0/9 | 73.7 → 81.0 |
| intellifold2 | 0.331 → 0.240 | -0.092 [-0.3945, +0.0888] | 2/9 → 0/9 | 2/9 → 0/9 | 80.0 → 77.5 |
| openbind0 | 0.268 → 0.262 | -0.007 [-0.2524, +0.1857] | 1/9 → 1/9 | 1/9 → 1/9 | 76.5 → 82.2 |
| mol1 | 0.401 → 0.354 | -0.046 [-0.1960, +0.1374] | 1/9 → 1/9 | 0/9 → 1/9 | 80.5 → 81.1 |
| chai1 | 0.268 → 0.326 | +0.058 [-0.0203, +0.1753] | 0/9 → 0/9 | 0/9 → 0/9 | 78.0 → 78.3 |

### Primary target-specific changes

Mean AF3 ipTM change (template design minus no-template design), three paired seeds per cell.

| Designer | VHH / PD-L1 | 1RI8 VHH / lysozyme | 5JYL scFv / P-cadherin |
|---|---:|---:|---:|
| alphafold3 | +0.160 | -0.112 | +0.171 |
| boltz2 | +0.197 | +0.028 | +0.081 |
| rosettafold3 | -0.043 | +0.092 | +0.069 |
| opendde | -0.135 | +0.026 | -0.048 |
| protenix2 | +0.310 | +0.141 | +0.191 |
| intellifold2 | -0.252 | +0.136 | +0.015 |
| openbind0 | -0.192 | +0.156 | +0.110 |
| mol1 | -0.014 | -0.008 | +0.211 |
| chai1 | +0.104 | -0.062 | -0.009 |

### Generation acceptance and observed runtime

Accepted counts sum unique exports within each campaign; a sequence repeated across campaigns can be counted more than once. Run-winner counts refer to the preselected winners assessed above. All original acceptance labels are retained. Runtime includes startup and cache reuse.

| Designer | Generation accepted sequences: no template → template | Exported run winners | Exported winners passing primary AF3 screen | Mean campaign seconds | Runtime ratio: template / no template |
|---|---:|---:|---:|---:|---:|
| alphafold3 | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 18.2 → 22.4 | 1.23× |
| boltz2 | 1 → 6 | 1/9 → 0/9 | 0/9 → 0/9 | 27.2 → 28.4 | 1.04× |
| rosettafold3 | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 21.8 → 23.1 | 1.06× |
| opendde | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 45.0 → 46.6 | 1.04× |
| protenix2 | 0 → 2 | 0/9 → 2/9 | 0/9 → 1/9 | 31.2 → 29.8 | 0.96× |
| intellifold2 | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 56.1 → 54.8 | 0.98× |
| openbind0 | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 23.7 → 21.5 | 0.91× |
| mol1 | 1 → 5 | 1/9 → 2/9 | 0/9 → 0/9 | 42.6 → 43.0 | 1.01× |
| chai1 | 0 → 0 | 0/9 → 0/9 | 0/9 → 0/9 | 28.2 → 28.7 | 1.02× |


Generation acceptance and AF3 assessment are different gates. Among the assessed
run winners, the number passing **both** original generation acceptance and the
primary AF3 screen increased from zero to one. The template-designed Protenix2
PD-L1 winner at seed 7 was an original accepted export and scored AF3 ipTM
**0.864** and ipSAE **0.801** under the primary assessment. Under the secondary
assessment the same sequence scored ipTM **0.450** and ipSAE **0.190**, with
apo/holo RMSD **7.04 Å**; it failed that screen. This is not a robust prediction
across both assessment conditions or evidence of binding. The other generation
exports were not all independently assessed: selection contributes one winner
per campaign, including rejected winners, rather than every accepted candidate.

![Paired template-design effects under both common AF3 assessments](assets/framework-template-design.png)

[Per-seed results and frozen inputs](framework-template-design-20261130.json) · [Vector figure](assets/framework-template-design.svg).

## Design protocol

- All nine compatible designers: AF3, Boltz2, RosettaFold3, OpenDDE, Protenix2,
  IntelliFold2, OpenBind0, MoL1 and Chai1. Both ESMFold2 variants are unsupported
  for structural templates and receive explicit unsupported entries.
- Three contexts: the bundled VHH/PD-L1 example, experimental 1RI8 VHH/lysozyme,
  and experimental 5JYL scFv/P-cadherin fragment.
- Two arms: no antibody MSA and no template, versus no antibody MSA with a masked
  framework template. Target sequences and frozen antigen MSAs stay identical.
- Paired seeds 7, 11 and 53. Each campaign uses eight cycles, two native ABMPNN
  samples per cycle, 100% CDR masking and fixed non-CDR sequence identities.
  The scFv design includes all six CDRs.
- **162 campaigns and 2,592 candidate assessments** in the completed comparison.
  Counts include duplicates and cached folds. Native default fast precision and
  all public acceptance filters are unchanged. Arm order is seeded and shuffled.

The 1RI8 and 5JYL templates come from their experimental parent structures.
PD-L1's starting binder lacks a matching experimental reference: its template
comes from a previously predicted unmodified-parent AF3 apo structure, generated
with framework MSA. Thus the antibody is MSA-free **during design**, while that
predicted scaffold prior was prepared using an MSA. Template provenance and exact
masked coordinates are retained with the results.

Only antibody-domain framework positions are templated. CDR atoms, scFv linker,
terminal extensions and other chains are removed. The same sparse framework
mapping and coordinate bytes are retained in every templated candidate prediction.
Initial masking, candidate folds and apo checks are inspected; protected sequence
identities and matched native ABMPNN checkpoint, seeds and sampling settings are
also checked. Framework coordinates are a conditioning input, not a hard lock on
the predicted output.

## Common AF3 assessments

Each campaign contributes the candidate with highest design-model ipTM, selected
before assessment, including candidates rejected by the generation filters.
Differently conditioned design scores are not used as the quality comparison.

Every winner receives apo and antigen-bound AF3 predictions under **both** of
these protocols:

1. **Primary:** framework-only antibody MSA, with no structural template. This
   matches the preceding [eleven-designer MSA study](all-designer-framework-msa.md)
   and asks whether gains persist without the design's template conditioning.
2. **Secondary:** single-sequence antibody input, with the same masked parent
   framework template for both design arms. This tests the newly requested
   template-assisted assessment mode.

Within each protocol, both sets of winners receive the same non-query information:
framework homologs or framework coordinates, plus unchanged target MSA evidence.
Each prediction uses seed 111, three recycles, 200 diffusion steps and one sample.
No target structural template or antibody/antigen binding pose is supplied.
The completed size is **648 winner-validation folds plus 12 unchanged-parent folds**.
Full PAE matrices are retained in compressed form for subsequent analysis.

The primary endpoint is paired mean AF3 ipTM change. Additional measurements are
ipSAE, bound and apo binder pLDDT, all numerical AF3 screening gates, original
generation acceptance and observed campaign runtime. Threshold counts use strict
**ipTM >0.7** and **ipSAE >0.6**. The repository's ipSAE uses the symmetric minimum
of its directional scores with PAE cutoff 10 Å. Mean binder pLDDT is atom-weighted
and shown on a 0–100 scale.

Each designer has nine seed/context pairs. Means weight contexts equally.
Intervals use 10,000 hierarchical bootstrap replicates, RNG seed 111: resample
contexts, then paired seeds within contexts. Three contexts provide limited
evidence about generalization. Candidate assessments are not independent
biological observations. AF3-designed winners use same-model reassessment;
the other eight designers have cross-model AF3 assessment.

## Parent controls and interpretation

The known 1RI8 complex has AF3 ipTM **0.840** under the primary protocol and
**0.810** under the secondary protocol. The unchanged 5JYL scFv complex remains
low: **0.211** and **0.179**, respectively, despite good folding confidence.
Failures on that context cannot therefore be interpreted as evidence of nonbinding.
The bundled VHH/PD-L1 starting pairing is not an experimentally validated binder.

Template-conditioned folding confidence can improve without better CDR-mediated
docking. A design advantage should be judged using matched assessments, paired
uncertainty, target-specific results and numerical/acceptance counts. Neither
confidence nor passing these screens demonstrates experimental binding.

Campaign runtime includes process startup, model loading, MPNN, prediction and
cache reuse. It describes this workflow and hardware, not pure kernel overhead
or a precision-matched architecture speed ranking.

## Reproduce

Restore the published frozen inputs, including exact antibody/antigen MSAs and
masked coordinate entries. This avoids dependence on a mutable MSA provider.
The helper writes local structure paths and verifies that rebuilding each masked
template reproduces its coordinate bytes and sparse query mapping.

```sh
python -m tools.restore_template_design_inputs \
  --report docs/framework-template-design-20261130.json --output runs/template-design

# Choose free physical GPUs; workers share per-model locks and one output directory.
python -m tools.run_framework_template_sweep --fixtures runs/template-design/fixtures.json \
  --gpu 0 --output runs/template-design

# Run unchanged parent controls once under each assessor condition.
python -m tools.assess_framework_design --fixtures runs/template-design/fixtures.json \
  --model alphafold3 --condition msa --parents-only --retain-pae \
  --gpu 0 --output runs/template-design/parents/msa
python -m tools.assess_framework_design --fixtures runs/template-design/fixtures.json \
  --model alphafold3 --condition template --parents-only --retain-pae \
  --gpu 0 --output runs/template-design/parents/template

python -m tools.report_framework_template_design --artifacts runs/template-design \
  --output runs/template-design/final-report.json
```

Each worker completes a model's paired campaigns and both AF3 assessment stages.
No GPU outside the specified physical device is selected. Failures remain explicit;
incomplete comparisons are refused by the collector unless `--allow-partial` is
requested. Partial reports are not published as the completed study. Checkpoints,
binary identities, runtime core source digest, frozen queries and MSA evidence
are verified from retained native inputs and provenance. ipSAE is independently
recomputed from the retained PAE arrays during collection.
