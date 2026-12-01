# Antibody templates: separate design and AF3 validation decisions

**No antibody MSA is supplied in either comparison. Antigen MSAs stay fixed.**
The template contains only the unchanged framework: CDR coordinates, linkers,
terminal extensions and other chains are withheld as in the preceding study.

There are two distinct questions. During **design**, a template changes the
backbone context and the sequences proposed by ABMPNN. During **validation**,
the sequences must stay identical so that only the AF3 template input changes.
Confusing these questions led to an overly broad earlier interpretation of
single-sequence-only design being better.

For design, six of nine mean scores favor the template and three favor no
template under the common template-assisted AF3 assessor. All nine paired 95%
intervals include zero on this small panel. These directions do not establish
universal winners or better binding.

For AF3 validation of the same 81 template-designed winners, the masked template
raises mean ipTM **0.272 → 0.347**, ipTM >0.7 counts **3 → 8**, and ipSAE >0.6
counts **1 → 6**. Mean framework Cα pLDDT rises **74.4 → 91.4**, and framework
RMSD to the supplied parent prior falls **4.59 → 0.51 Å**. The last measurement
is deviation from the supplied scaffold, not experimental truth for new designs.
Framework confidence improves for every designer's group; mean ipTM improves in
eight of nine. All full numerical AF3 screen counts remain zero.

The native 1RI8 VHH and 5JYL scFv controls also show better framework accuracy
against experimental coordinates with the masked template. These controls support
using the known scaffold prior for validation; they do not establish binding-pose
accuracy or experimental affinity of new sequences.

All table counts are out of **nine winners per designer per arm**. AF3-designed
rows use same-model reassessment. The other eight designers have cross-model
AF3 assessment. The ESMFold2 variants do not consume structural templates.

## 1. Template during design

No antibody MSA in either design arm. AF3 validation uses the same framework template for both sets. Each cell averages nine winners.

| Designer | Design without template: AF3 ipTM | Design with template: AF3 ipTM | ipTM >0.7: without → with | ipSAE >0.6: without → with |
|---|---:|---:|---:|---:|
| alphafold3 | 0.318 | 0.501 | 1 → 4 | 0 → 2 |
| boltz2 | 0.307 | 0.314 | 2 → 0 | 2 → 0 |
| rosettafold3 | 0.308 | 0.415 | 0 → 0 | 0 → 0 |
| opendde | 0.358 | 0.424 | 2 → 2 | 2 → 2 |
| protenix2 | 0.211 | 0.285 | 0 → 0 | 0 → 0 |
| intellifold2 | 0.331 | 0.240 | 2 → 0 | 2 → 0 |
| openbind0 | 0.268 | 0.262 | 1 → 1 | 1 → 1 |
| mol1 | 0.401 | 0.354 | 1 → 1 | 0 → 1 |
| chai1 | 0.268 | 0.326 | 0 → 0 | 0 → 0 |

## 2. Template during AF3 validation

The same nine template-designed winners per designer are predicted with or without a framework template. No antibody MSA is supplied in either AF3 condition. This changes only the validator input, not the designed sequences.

| Designer | AF3 single sequence only: ipTM | AF3 with framework template: ipTM | ipTM >0.7: without → with | Framework Cα pLDDT: without → with |
|---|---:|---:|---:|---:|
| alphafold3 | 0.333 | 0.501 | 2 → 4 | 82.1 → 93.1 |
| boltz2 | 0.324 | 0.314 | 0 → 0 | 77.7 → 91.9 |
| rosettafold3 | 0.343 | 0.415 | 0 → 0 | 75.9 → 90.2 |
| opendde | 0.278 | 0.424 | 0 → 2 | 79.3 → 92.4 |
| protenix2 | 0.251 | 0.285 | 1 → 0 | 71.5 → 91.9 |
| intellifold2 | 0.182 | 0.240 | 0 → 0 | 55.7 → 89.4 |
| openbind0 | 0.202 | 0.262 | 0 → 1 | 81.0 → 91.7 |
| mol1 | 0.301 | 0.354 | 0 → 1 | 82.5 → 91.8 |
| chai1 | 0.230 | 0.326 | 0 → 0 | 63.9 → 90.0 |

## Experimental parent controls

Cα RMSD compares the antibody framework to its experimental structure after framework superposition. It does not measure the antibody–antigen docking pose.

| Parent | Apo framework RMSD, Å: single → template | Bound framework RMSD, Å: single → template | Bound ipTM: single → template |
|---|---:|---:|---:|
| 1ri8 | 8.03 → 0.28 | 3.35 → 0.26 | 0.285 → 0.810 |
| 5jyl | 1.03 → 0.36 | 3.21 → 0.45 | 0.297 → 0.179 |

## How to interpret the two tables

In table 1, **only the design input changes**. Both groups receive the same
framework template during AF3 assessment. A higher mean is a descriptive pilot
result; it does not imply a statistically established or universal improvement.
The complete paired intervals and threshold counts remain in the
[preceding design study](framework-template-design.md).

In table 2, **only the AF3 validation input changes**. Every row compares the
same nine sequences selected from the template-designed arm before assessment.
Antibody MSAs are empty in both conditions. A modestly higher single-sequence
ipTM for Boltz2-designed sequences does not establish better structural accuracy;
its paired interval includes zero, while its framework confidence improves with
the template. Judging a validator solely by the number of high scores is unsafe:
the purpose is structural accuracy and discrimination, rather than score inflation.

The current default remains single-sequence antibody PercentX design with a
masked framework template. This is a starting configuration, with explicit
`--no-framework-template` and `--framework-msa` alternatives. These measurements
support separate model/target decisions during design and scaffold checks during
validation.

## Matched validation protocol

The original [paired study](framework-template-design.md) supplied 162 selected
winners: nine compatible designers, three contexts, three paired seeds, and two
design arms. Each campaign used eight cycles and two ABMPNN samples per cycle.
Its AF3 assessor used seed 111, three recycles, 200 diffusion steps, one sample
and default native fast precision.

This follow-up adds **330 AF3 query-only predictions**: apo and antigen-bound
folds for all 162 winners plus three unchanged parents. The corresponding 330
template-assisted predictions are reused. Before reuse, each worker replays all
three parent apo/holo pairs: **12 replay folds matched the original structures
byte-for-byte** across the two GPUs. Native binary/checkpoint hashes, sequences,
seeds and inference budgets are checked for every pair.

The new input is copied directly from the retained template-assisted input, then
only antibody A's `templates` list is emptied. Query sequence, antigen sequence,
antigen MSA and every other input field stay identical. Empty antibody paired
and unpaired MSAs are required. Both conditions retain full PAE matrices; the
collector recomputes ipSAE independently from them. The repository's symmetric-min
ipSAE uses PAE cutoff 10 Å. Threshold counts use strict >0.7 and >0.6 comparisons.

All 165 paired cases completed without inference failures. The AF3 inference and
metric implementations are unchanged from the preceding study; the intervening
production change affected the default design-conditioning policy. The paired
replay checks provide an additional inference regression check before reusing
cached predictions.

The [machine-readable report](antibody-template-choices-20261130.json) includes
both design arms under both AF3 conditions, parent controls, paired intervals,
source/checkpoint identities and the replay checks. Three contexts and one AF3
assessment seed provide limited generalization. The experimental controls use
their own framework coordinates with CDRs withheld; this is scaffold-conditioned
prediction, not blind prediction of an unknown fold.

## Reproduce

First generate the cached template-assisted validation artifacts using the
[paired study's frozen-input recipe](framework-template-design.md). Then select a
physical GPU reserved for the follow-up. The startup idle check is not a resource
reservation against subsequently scheduled jobs.

```sh
python -m tools.benchmark_af3_template_validation \
  --study runs/template-design --gpu 0 --output runs/af3-template-ablation
# A second worker can use another reserved GPU with the same output directory.

python -m tools.report_antibody_template_choices \
  --study runs/template-design --artifacts runs/af3-template-ablation \
  --design-report docs/framework-template-design-20261130.json \
  --output runs/af3-template-ablation/report.json
```

Workers share per-case locks and skip completed cases. The collector refuses
missing cases unless partial output is explicitly requested. A completed output
directory can be revisited without restarting GPU prediction.

## Antibody AF3 validation default

`proteinhunters-predict --model alphafold3` now uses the saved masked framework
for antibody exports and clears antibody paired/unpaired MSAs. Target evidence
is preserved. Protein and other-model prediction policies are unchanged.

```sh
proteinhunters-predict --design runs/antibody/exports/design-000 \
  --model alphafold3 --role independent --template-free-check \
  --output runs/antibody-af3-validation
```

Use `--role self` for AF3-designed sequences. New generation exports embed the
antibody type, CDR positions and template provenance, so the parent file need not
remain at its original path. A missing or altered scaffold fails explicitly.
For older exports, supply `--binder-type antibody --cdr-positions RANGES
--framework-template parent.pdb` (and the template chain/positions when needed).
The explicit `--no-framework-template` mode removes all antibody templates and
MSAs. `--template-free-check` runs both modes in one resident AF3 session and
retains separate metrics under `design-000/` and `design-000/template-free/`.
Each directory records the exact `validation_input.json` and conditioning policy.
The overall command fails if either requested check fails.

A production-path GPU smoke test on a Boltz2-designed 1RI8 sequence completed all
four folds (primary/secondary, apo/bound). Primary structures matched the prior
study byte-for-byte at seed 111, three recycles and 200 diffusion steps.
