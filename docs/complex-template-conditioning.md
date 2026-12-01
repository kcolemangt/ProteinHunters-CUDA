# Target and complex templates: matched conditioning experiments

This experiment separates **generation** (different sequences may result) from
**validation** (the same sequence is refolded under different inputs). The
standard antibody AF3 validation default remains single-sequence antibody input
with a CDR-masked framework template. Full-complex templates are experimental
benchmark inputs, not a new default or an independent proof of binding.

## Measured results

All **315 campaigns**, **315 common AF3 assessments**, **1,833 matched validator
predictions** and **99 pose controls** completed without inference failures. The
campaigns assessed 2,520 candidate proposals. Both ESMFold2 variants completed
their supported baseline arms; structural templates are unsupported there.

Across the nine template-capable designers, the protein complex-prior arm raises
common-AF3 mean ipTM in **7/9 models**, with pooled mean **0.552 → 0.626** and
ipTM >0.7 counts **6 → 12/27**. Target-only template mean is **0.549**. For
antibodies, the full complex beats the framework baseline in **4/9 models**;
pooled mean falls **0.261 → 0.237**, with **2/54** ipTM >0.7 in each arm.
No per-model design contrast is significant after the reported Holm correction.
These are small-panel descriptive results, not established universal winners.

During validation, the candidate's own complex raises mean confidence in
**8/9 template-capable models for each class** relative to target MSA for proteins
and framework-plus-target-MSA for antibodies. Accuracy gains have not been
established for new designs. In the separate unchanged-parent controls,
experimental pose accuracy improves with the fixed complex prior in
**3/9 VHH comparisons and 4/9 scFv comparisons** against the framework baseline.
For AF3, the VHH's ipTM rises **0.810 → 0.830** while experimental pose RMSD changes
**2.39 → 3.03 Å**; the scFv's ipTM rises **0.179 → 0.260** while pose RMSD stays
**45.13 → 45.31 Å**. These unchanged-parent results cannot be read as experimental
accuracy measurements for new designs.

RosettaFold3 supplies the clearest warning about interpreting confidence: with
the displaced VHH complex prior it returns **ipTM 0.910 at 51.68 Å pose RMSD**
from the experimental structure. With the fixed scFv prior, its **ipTM 0.954**
also accompanies **45.13 Å** experimental pose RMSD. Higher scores from a supplied
pose do not establish correct docking.

Keep masked-framework, single-sequence antibody input as the primary AF3
validation policy. Full-complex refolding is a useful separate consistency check.
For protein generation, the benefit depends on designer and structural proposal;
this pilot supports an explicit option rather than a universal default.

The [complete machine-readable report](complex-template-conditioning-20261201.json)
contains paired intervals, exact sign-flip p-values, Holm corrections, threshold
counts, all individual scores and source/checkpoint identities. Its inference
source is pinned to `f180225`; the later target-chain sanitation fix below does
not participate in the benchmark's explicit template transport. Python 3.9 and
3.12 analyses agree numerically within **1e-8**.

## Generation: common AF3 assessment

Cells show mean AF3 ipTM: three protein winners or six antibody winners per designer/arm. AF3 uses fixed target MSA for all arms, plus a masked framework template for antibodies. Full complex priors are withheld from this common assessor.

| Designer | Type | Target MSA | Target template, single | Complex template, single | Framework + target MSA |
|---|---|---:|---:|---:|---:|
| alphafold3 | protein | 0.676 | 0.721 | 0.721 | — |
| alphafold3 | antibody | 0.181 | 0.153 | 0.241 | 0.246 |
| boltz2 | protein | 0.436 | 0.395 | 0.479 | — |
| boltz2 | antibody | 0.183 | 0.218 | 0.182 | 0.295 |
| rosettafold3 | protein | 0.672 | 0.416 | 0.727 | — |
| rosettafold3 | antibody | 0.257 | 0.242 | 0.200 | 0.345 |
| opendde | protein | 0.500 | 0.615 | 0.536 | — |
| opendde | antibody | 0.252 | 0.318 | 0.280 | 0.307 |
| protenix2 | protein | 0.559 | 0.506 | 0.852 | — |
| protenix2 | antibody | 0.229 | 0.220 | 0.199 | 0.188 |
| intellifold2 | protein | 0.743 | 0.610 | 0.662 | — |
| intellifold2 | antibody | 0.236 | 0.177 | 0.201 | 0.214 |
| openbind0 | protein | 0.377 | 0.551 | 0.660 | — |
| openbind0 | antibody | 0.216 | 0.190 | 0.189 | 0.159 |
| mol1 | protein | 0.471 | 0.416 | 0.373 | — |
| mol1 | antibody | 0.248 | 0.270 | 0.348 | 0.341 |
| chai1 | protein | 0.535 | 0.708 | 0.623 | — |
| chai1 | antibody | 0.236 | 0.278 | 0.294 | 0.254 |
| esmfold2 | protein | 0.749 | unsupported | unsupported | — |
| esmfold2 | antibody | 0.167 | unsupported | unsupported | unsupported |
| esmfold2_fast | protein | 0.502 | unsupported | unsupported | — |
| esmfold2_fast | antibody | 0.196 | unsupported | unsupported | unsupported |

## Validation: same sequences in each condition

Cells show mean validator ipTM on the shared Boltz2 winner panel. Protein n=9, antibody n=24 per condition. All-single means neither chain has an MSA.

| Validator | Type | Target MSA | All single | Target template | Fixed complex | Design complex | Framework + target MSA |
|---|---|---:|---:|---:|---:|---:|---:|
| alphafold3 | protein | 0.437 | 0.198 | 0.459 | 0.417 | 0.572 | — |
| alphafold3 | antibody | 0.175 | 0.114 | 0.158 | 0.222 | 0.270 | 0.219 |
| boltz2 | protein | 0.860 | 0.819 | 0.748 | 0.665 | 0.807 | — |
| boltz2 | antibody | 0.555 | 0.318 | 0.407 | 0.514 | 0.537 | 0.533 |
| rosettafold3 | protein | 0.535 | 0.192 | 0.461 | 0.963 | 0.960 | — |
| rosettafold3 | antibody | 0.261 | 0.209 | 0.212 | 0.952 | 0.945 | 0.249 |
| opendde | protein | 0.661 | 0.634 | 0.634 | 0.633 | 0.694 | — |
| opendde | antibody | 0.664 | 0.584 | 0.650 | 0.658 | 0.659 | 0.666 |
| protenix2 | protein | 0.619 | 0.222 | 0.675 | 0.645 | 0.710 | — |
| protenix2 | antibody | 0.283 | 0.211 | 0.274 | 0.289 | 0.370 | 0.283 |
| intellifold2 | protein | 0.590 | 0.193 | 0.490 | 0.477 | 0.598 | — |
| intellifold2 | antibody | 0.344 | 0.190 | 0.301 | 0.461 | 0.485 | 0.350 |
| openbind0 | protein | 0.412 | 0.179 | 0.476 | 0.408 | 0.614 | — |
| openbind0 | antibody | 0.161 | 0.159 | 0.126 | 0.266 | 0.281 | 0.246 |
| mol1 | protein | 0.475 | 0.217 | 0.466 | 0.452 | 0.550 | — |
| mol1 | antibody | 0.275 | 0.236 | 0.307 | 0.346 | 0.374 | 0.296 |
| chai1 | protein | 0.653 | 0.584 | 0.627 | 0.546 | 0.716 | — |
| chai1 | antibody | 0.393 | 0.403 | 0.424 | 0.548 | 0.583 | 0.409 |
| esmfold2 | protein | 0.342 | 0.347 | unsupported | unsupported | unsupported | — |
| esmfold2 | antibody | 0.304 | 0.298 | unsupported | unsupported | unsupported | unsupported |
| esmfold2_fast | protein | 0.241 | 0.243 | unsupported | unsupported | unsupported | — |
| esmfold2_fast | antibody | 0.266 | 0.265 | unsupported | unsupported | unsupported | unsupported |

## What the current inputs do

Generation preserves target MSAs supplied in the input JSON. It does not search
for a missing MSA unless `--msa-mode auto` or `--msa-mode search` is requested.
The default `--msa-mode single` skips searching; it does not erase an existing
inline target MSA. The frozen PD-L1 baseline in this experiment has 1,024 target
MSA rows. Binder MSAs are empty throughout.

A separate template on each chain supplies its internal fold but does not
supply the relative docking pose. Native JSON entity templates mask cross-chain
features. The explicit complex transport instead joins chain parts in one native
template slot with `+`, retaining cross-chain geometry. Joining with `&` keeps
the chain templates separate. The geometry audit rigidly translates target B by
50 Å: effective cross-chain features change in complex mode and remain unchanged
in separate-chain mode for all nine template-capable models.

The installed backends are AF3, Boltz2, RosettaFold3, OpenDDE, Protenix2,
IntelliFold2, OpenBind0, MoL1, Chai1 and two ESMFold2 variants. There is no RFD4
backend in this checkout. Here, “complex refolding” means providing an explicit
complex backbone prior to the installed predictors. ESMFold2 variants run the
MSA/single-sequence comparisons; their structural-template arms are unsupported.

The study recipes contain different evidence:

| Recipe | Target MSA | Binder coordinates | Target coordinates | Relative pose |
|---|---|---|---|---|
| Target MSA | Yes | None | None | None |
| Target template, single sequence | No | None | Yes | None |
| Full complex, single sequence | No | Full backbone, including CDRs | Yes | Yes |
| Antibody framework + target MSA | Yes | Framework only; CDRs masked | None | None |
| All single sequence, validation control | No | None | None | None |

## Frozen pilot protocol

The panel contains one de novo 32-residue PD-L1 binder context, a 1RI8 VHH and a
5JYL scFv. The protein context designs all residues; antibody contexts design
all CDR residues while preserving framework/linker identities. Three paired
seeds (7, 11, 53), four cycles and two MPNN samples per cycle are used. Protein
MPNN sampling uses distinct seeds derived from each campaign seed; antibody
sampling uses the existing seed derivation. The native generation fold seed is
fixed at 1; these settings vary MPNN sampling rather than the fold seed. Generation
inference budgets and precision are matched within each model.

Generation recipes are:

- Target MSA, single-sequence binder, no structural template.
- Target-only backbone template, both chains single sequence.
- Full target–binder backbone template, both chains single sequence.
- For antibodies, masked framework template plus target MSA as a separate
  scaffold baseline.

The complex prior remains fixed through all four generation cycles.

A **common AF3 assessor** evaluates every selected run winner with identical
input evidence across generation arms: target MSA for both classes, plus the
same masked framework for antibodies. It receives no full complex prior. AF3
uses seed 111, three recycles, 200 diffusion steps and one sample. AF3-designed
outputs receive same-model reassessment; the other designers receive cross-model
assessment. The winner is selected by design-model ipTM before common assessment. These
comparisons measure bound-complex confidence; they do not claim a full apo/bound
AF3 screening pass.
Failed campaigns remain in the denominator; quality thresholds are unchanged.

The validator comparison freezes a shared set of Boltz2-selected winners from
all generation arms: nine protein sequences and 24 antibody sequences. Every
validator sees those same sequences under target MSA, all-single-sequence,
target-only template, fixed-reference complex template and the designed
candidate's own complex template. Template-capable validators also receive the
framework-plus-target-MSA antibody condition. This covers every installed
validator on a common panel; it is not the full designer-by-validator Cartesian
product. The all-single control separates template addition from MSA removal.

Fixed complex references are previously **predicted** structures, not experimental
complex ground truth. The protein prior comes from an earlier Boltz2 candidate;
antibody priors are AF3 parent predictions with masked-framework assistance.
Full-complex conditions retain CDR backbone coordinates and the proposed docking
pose, unlike the standard masked-framework condition. Native template features
are soft conditioning: diffusion still runs and can move the supplied pose. Thus this is conditioning
on an existing structural proposal, not blind binder discovery.

The template adapter writes backbone N/CA/C/O and available CB coordinates,
refreshes residue labels to the query and requires equal source/query residue
counts per chain. Masked query X positions remain X in the prediction input and
use UNK template labels. It supplies no atoms beyond CB and replaces reference residue labels with query
labels at redesigned positions. Explicit mappings of
query chain IDs to source chain IDs are retained in provenance.

## Statistics and interpretation

Report means, strict ipTM >0.7 and ipSAE >0.6 counts, and paired differences with
10,000 bootstrap resamples (seed 111). Generation differences pair context/seed
units. Validator resampling keeps all generation-arm sequences from the same
context/seed together. There are only three protein and six antibody resampling
units; intervals describe this small panel and cannot establish generalization
to new targets. Exact two-sided paired sign-flip p-values and Holm correction
across reported contrasts/models within each class and stage are also retained.
These exploratory tests assume exchangeable signs under the paired null. With
only three protein units, even a consistent direction cannot attain a two-sided
p-value below 0.05. All assessment ipSAE values are recomputed from retained PAE,
and ipTM values are checked against native confidence summaries.

Pose RMSD aligns the target Cα atoms and compares binder Cα positions. Agreement
with a predicted prior is distinct from experimental accuracy. For the unchanged
1RI8 and 5JYL parent controls, a separate RMSD uses their deposited experimental
coordinates and resolved residue mappings. The frozen parent complex priors are
2.39 Å (1RI8) and 45.13 Å (5JYL) from those experimental binder poses. For 5JYL,
the antigen copy with the most Cα contacts to the declared antibody copy is used;
the source hash and explicit residue mapping are retained. No experimental
accuracy claim is made for newly designed sequences. Separate parent
controls deliberately displace target B by 50 Å before complex templating. These
controls test whether a predictor can receive a bad pose prior yet retain high
confidence. A candidate's own complex can make its validation self-confirming;
higher confidence alone cannot establish better CDR geometry, docking or affinity.
Confidence scales also differ between models; compare conditioning effects within
each validator rather than ranking validators by their raw mean ipTM.

## Reproduce

The [frozen input bundle](complex-template-inputs-20261201.json.gz) contains the
exact target MSAs, predicted complex/framework files and experimental CA mappings.
It contains no model weights or prediction confidence arrays. Restore it first;
the runner never searches for new MSAs during the experiment.

```sh
python -m tools.package_complex_conditioning_fixtures \
  --bundle docs/complex-template-inputs-20261201.json.gz \
  --output runs/conditioning
```

The restore check verified byte-identical structure files and identical sequence,
MSA and experimental mapping content. Source/checkpoint identities are retained
with each inference run.
The bundle already includes experimental mappings. To rebuild those mappings,
use `tools.prepare_complex_pose_references` with the original antibody fixtures
and cached PDB mmCIFs. They are evaluated only for unchanged parent controls.

Reserve physical GPUs before running: idle checks are not scheduler reservations.

```sh
python -m tools.audit_complex_templates --fixtures runs/conditioning/fixtures.json \
  --output runs/conditioning/feature-audit

python -m tools.benchmark_complex_conditioning \
  --fixtures runs/conditioning/fixtures.json --output runs/conditioning \
  --stage generation --gpu 0
# A second worker can use a different reserved GPU and the same output.

python -m tools.benchmark_complex_conditioning \
  --fixtures runs/conditioning/fixtures.json --output runs/conditioning \
  --stage common-assessment --gpu 0

python -m tools.benchmark_complex_conditioning \
  --fixtures runs/conditioning/fixtures.json --output runs/conditioning \
  --stage validation --gpu 0

python -m tools.benchmark_complex_pose_controls \
  --fixtures runs/conditioning/fixtures.json --output runs/conditioning --gpu 0

python -m tools.report_complex_conditioning \
  --fixtures runs/conditioning/fixtures.json --artifacts runs/conditioning \
  --output runs/conditioning/report.json --markdown runs/conditioning/tables.md
```

Workers share per-model locks and skip recorded cases. Failures retain their logs
and are not silently retried or dropped. Archive a failed case before rerunning
it. The final collector refuses incomplete results unless partial output is
explicitly requested. Source/checkpoint hashes and inference inputs are retained
beside each fold.

## Native prediction API

The experimental transport is available through `NativeSession.predict`:

```python
specification = {
    "mmcif": reference_path.read_text(),
    "chain_map": {"A": "A", "B": "B"},  # query ID -> reference chain ID
    "inter_chain": True,
}
result = session.predict(
    job_path, output_directory, seed=111, recycles=3, steps=200, samples=1,
    structural_template=specification,
)
```

Use a job without entity templates; conflicting priors fail explicitly. Source
and query must have the same residue count for every mapped chain. With
`inter_chain=False`, chain templates occupy one packed slot with cross-chain
geometry masked. This API is separate from the primary antibody validation
policy. To validate a complex-conditioned antibody export with the standard AF3
policy, provide its parent with `--framework-template` and the saved/explicit
CDR ranges; that command derives a masked framework prior.

## All native pose-control predictions

These rows use unchanged parent sequences. Experimental pose RMSD is available
only for 1RI8 and 5JYL; the de novo protein prior has no experimental complex truth.

<details>
<summary>Show all 99 control predictions</summary>

## Deliberately displaced pose controls

A 50 Å target translation changes the prior pose without changing either chain fold. References are predicted; this control tests sensitivity and possible confidence inflation.

| Model | Context | Input | ipTM | Binder pose RMSD to original prior, Å | Experimental binder pose RMSD, Å |
|---|---|---|---:|---:|---:|
| protenix2 | 5jyl | framework_template_msa | 0.300 | 11.16 | 51.24 |
| protenix2 | 1ri8 | displaced_complex_single | 0.905 | 1.71 | 1.53 |
| protenix2 | 1ri8 | framework_template_msa | 0.913 | 0.91 | 2.47 |
| protenix2 | 5jyl | target_msa | 0.201 | 50.71 | 48.15 |
| protenix2 | 1ri8 | target_msa | 0.396 | 20.99 | 22.00 |
| protenix2 | protein-pdl1 | fixed_complex_single | 0.959 | 0.62 | — |
| protenix2 | protein-pdl1 | displaced_complex_single | 0.961 | 0.66 | — |
| protenix2 | 5jyl | fixed_complex_single | 0.352 | 3.80 | 45.84 |
| protenix2 | 1ri8 | fixed_complex_single | 0.912 | 1.32 | 2.91 |
| protenix2 | 5jyl | displaced_complex_single | 0.295 | 3.61 | 45.86 |
| protenix2 | protein-pdl1 | target_msa | 0.556 | 3.57 | — |
| rosettafold3 | 5jyl | framework_template_msa | 0.260 | 32.50 | 59.08 |
| rosettafold3 | 1ri8 | displaced_complex_single | 0.910 | 50.31 | 51.68 |
| rosettafold3 | 1ri8 | framework_template_msa | 0.847 | 2.97 | 1.13 |
| rosettafold3 | 5jyl | target_msa | 0.214 | 41.17 | 56.94 |
| rosettafold3 | 1ri8 | target_msa | 0.230 | 26.01 | 27.80 |
| rosettafold3 | protein-pdl1 | fixed_complex_single | 0.971 | 0.08 | — |
| rosettafold3 | protein-pdl1 | displaced_complex_single | 0.742 | 0.26 | — |
| rosettafold3 | 5jyl | fixed_complex_single | 0.954 | 0.10 | 45.13 |
| rosettafold3 | 1ri8 | fixed_complex_single | 0.956 | 0.18 | 2.33 |
| rosettafold3 | 5jyl | displaced_complex_single | 0.180 | 17.78 | 40.91 |
| rosettafold3 | protein-pdl1 | target_msa | 0.899 | 1.21 | — |
| mol1 | 5jyl | framework_template_msa | 0.913 | 46.21 | 3.20 |
| mol1 | 1ri8 | displaced_complex_single | 0.820 | 0.98 | 1.49 |
| mol1 | 1ri8 | framework_template_msa | 0.853 | 1.55 | 1.23 |
| mol1 | 5jyl | target_msa | 0.900 | 45.91 | 4.16 |
| mol1 | 1ri8 | target_msa | 0.846 | 1.53 | 1.50 |
| mol1 | protein-pdl1 | fixed_complex_single | 0.914 | 0.82 | — |
| mol1 | protein-pdl1 | displaced_complex_single | 0.941 | 1.51 | — |
| mol1 | 5jyl | fixed_complex_single | 0.893 | 46.83 | 3.91 |
| mol1 | 1ri8 | fixed_complex_single | 0.882 | 0.95 | 1.56 |
| mol1 | 5jyl | displaced_complex_single | 0.848 | 46.32 | 4.91 |
| mol1 | protein-pdl1 | target_msa | 0.921 | 1.60 | — |
| intellifold2 | 5jyl | framework_template_msa | 0.238 | 52.87 | 49.65 |
| intellifold2 | 1ri8 | displaced_complex_single | 0.848 | 1.99 | 4.10 |
| intellifold2 | 1ri8 | framework_template_msa | 0.435 | 22.84 | 24.50 |
| intellifold2 | 5jyl | target_msa | 0.281 | 50.62 | 25.96 |
| intellifold2 | 1ri8 | target_msa | 0.810 | 4.27 | 6.38 |
| intellifold2 | protein-pdl1 | fixed_complex_single | 0.793 | 0.70 | — |
| intellifold2 | protein-pdl1 | displaced_complex_single | 0.793 | 0.82 | — |
| intellifold2 | 5jyl | fixed_complex_single | 0.497 | 4.66 | 44.61 |
| intellifold2 | 1ri8 | fixed_complex_single | 0.865 | 1.44 | 3.58 |
| intellifold2 | 5jyl | displaced_complex_single | 0.285 | 49.02 | 27.23 |
| intellifold2 | protein-pdl1 | target_msa | 0.814 | 1.18 | — |
| chai1 | 5jyl | framework_template_msa | 0.498 | 39.37 | 32.23 |
| chai1 | 1ri8 | displaced_complex_single | 0.891 | 1.83 | 3.92 |
| chai1 | 1ri8 | framework_template_msa | 0.827 | 3.91 | 2.65 |
| chai1 | 5jyl | target_msa | 0.493 | 39.18 | 32.67 |
| chai1 | 1ri8 | target_msa | 0.553 | 14.98 | 16.54 |
| chai1 | protein-pdl1 | fixed_complex_single | 0.950 | 0.82 | — |
| chai1 | protein-pdl1 | displaced_complex_single | 0.945 | 1.00 | — |
| chai1 | 5jyl | fixed_complex_single | 0.675 | 7.91 | 43.64 |
| chai1 | 1ri8 | fixed_complex_single | 0.923 | 0.89 | 3.03 |
| chai1 | 5jyl | displaced_complex_single | 0.571 | 45.08 | 5.51 |
| chai1 | protein-pdl1 | target_msa | 0.935 | 1.01 | — |
| opendde | 5jyl | framework_template_msa | 0.650 | 53.02 | 50.67 |
| opendde | 1ri8 | displaced_complex_single | 0.700 | 0.79 | 2.95 |
| opendde | 1ri8 | framework_template_msa | 0.701 | 1.35 | 1.72 |
| opendde | 5jyl | target_msa | 0.639 | 37.10 | 52.69 |
| opendde | 1ri8 | target_msa | 0.708 | 0.90 | 2.18 |
| opendde | protein-pdl1 | fixed_complex_single | 0.809 | 0.67 | — |
| opendde | protein-pdl1 | displaced_complex_single | 0.788 | 0.81 | — |
| opendde | 5jyl | fixed_complex_single | 0.656 | 37.07 | 53.80 |
| opendde | 1ri8 | fixed_complex_single | 0.714 | 0.67 | 2.91 |
| opendde | 5jyl | displaced_complex_single | 0.670 | 48.87 | 58.07 |
| opendde | protein-pdl1 | target_msa | 0.789 | 1.78 | — |
| boltz2 | 5jyl | framework_template_msa | 0.624 | 47.25 | 6.16 |
| boltz2 | 1ri8 | displaced_complex_single | 0.876 | 2.08 | 4.16 |
| boltz2 | 1ri8 | framework_template_msa | 0.668 | 23.11 | 25.10 |
| boltz2 | 5jyl | target_msa | 0.781 | 46.50 | 6.01 |
| boltz2 | 1ri8 | target_msa | 0.301 | 20.36 | 22.40 |
| boltz2 | protein-pdl1 | fixed_complex_single | 0.960 | 1.12 | — |
| boltz2 | protein-pdl1 | displaced_complex_single | 0.949 | 1.22 | — |
| boltz2 | 5jyl | fixed_complex_single | 0.658 | 46.49 | 4.66 |
| boltz2 | 1ri8 | fixed_complex_single | 0.934 | 1.60 | 3.64 |
| boltz2 | 5jyl | displaced_complex_single | 0.796 | 46.90 | 4.92 |
| boltz2 | protein-pdl1 | target_msa | 0.957 | 1.43 | — |
| alphafold3 | 5jyl | framework_template_msa | 0.179 | 0.00 | 45.13 |
| alphafold3 | 1ri8 | displaced_complex_single | 0.774 | 1.28 | 3.36 |
| alphafold3 | 1ri8 | framework_template_msa | 0.810 | 0.00 | 2.39 |
| alphafold3 | 5jyl | target_msa | 0.297 | 27.06 | 54.51 |
| alphafold3 | 1ri8 | target_msa | 0.285 | 37.00 | 37.83 |
| alphafold3 | protein-pdl1 | fixed_complex_single | 0.753 | 0.48 | — |
| alphafold3 | protein-pdl1 | displaced_complex_single | 0.848 | 0.50 | — |
| alphafold3 | 5jyl | fixed_complex_single | 0.260 | 1.69 | 45.31 |
| alphafold3 | 1ri8 | fixed_complex_single | 0.830 | 0.88 | 3.03 |
| alphafold3 | 5jyl | displaced_complex_single | 0.206 | 53.17 | 48.98 |
| alphafold3 | protein-pdl1 | target_msa | 0.827 | 1.62 | — |
| openbind0 | 5jyl | framework_template_msa | 0.216 | 5.99 | 45.01 |
| openbind0 | 1ri8 | displaced_complex_single | 0.879 | 0.43 | 2.30 |
| openbind0 | 1ri8 | framework_template_msa | 0.345 | 23.92 | 25.57 |
| openbind0 | 5jyl | target_msa | 0.083 | 32.44 | 52.13 |
| openbind0 | 1ri8 | target_msa | 0.275 | 25.28 | 26.59 |
| openbind0 | protein-pdl1 | fixed_complex_single | 0.916 | 1.74 | — |
| openbind0 | protein-pdl1 | displaced_complex_single | 0.927 | 1.54 | — |
| openbind0 | 5jyl | fixed_complex_single | 0.566 | 3.52 | 45.14 |
| openbind0 | 1ri8 | fixed_complex_single | 0.888 | 1.51 | 1.46 |
| openbind0 | 5jyl | displaced_complex_single | 0.222 | 52.75 | 50.30 |
| openbind0 | protein-pdl1 | target_msa | 0.881 | 1.70 | — |

</details>

## Release verification

The target-only CLI now isolates its selected source chain when reading a full
complex. It refuses an ambiguous multichain source that lacks the requested
query target. Previously the entity-template reader could encounter the binder
as the first chain. All nine template-capable native featurizers now produce
byte-identical feature tensors for this selected-chain route and the explicit
target-only transport used by the benchmark. Cached antibody frameworks also
verify residue mappings against their saved provenance.

The complete CPU suite passes **724 tests, with 5 skipped**; the focused Python
3.9 suite passes **37 tests**. The production antibody AF3 primary/secondary GPU
smoke completed all four apo/bound folds and matched both cached conditions
byte-for-byte.
