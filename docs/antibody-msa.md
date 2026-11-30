# Framework MSAs: antibody controls and matched CDR design

**Framework-only MSAs substantially improve AF3 folding of the five tested VHH
controls. The five scFv constructs already have high framework confidence without
MSAs.** The benefit varies by model and antibody format; these results do not
establish a universal antibody MSA requirement.

The [follow-up comparison across all eleven designers](all-designer-framework-msa.md)
extends the paired design experiment below, with common AF3 validation of every
run winner. This page retains the original folding controls and AF3/Boltz2 study.

The design comparison uses the same targets, target MSAs, CDR masks, MPNN seeds,
budgets and acceptance filters in both arms. Winners are then assessed under
identical inputs. This separates better sequences from simply giving more
information to the model used for scoring.

The completed study contains **1,193 executed structure predictions**, including
390 known-control folds, 48 earlier-design folds, 589 design-stage folds,
156 winner/parent reassessment folds and ten stock AF3 checks. The 576 candidate
assessments in the 36 campaigns include cached/repeated sequences; they are not
576 independent designs or necessarily 576 new native predictions.

![Measured framework confidence and accuracy across eleven models](assets/antibody-msa.png)

## Ten known experimental constructs

These are five VHHs and five single-chain Fv constructs with experimental
coordinates. Terminal expression extensions are trimmed to the outer antibody
domain boundaries; native interdomain linkers are retained. No experimental
coordinates are supplied as predictor templates.
All ten controls are predicted alone, without antigen; this matrix tests antibody
folding rather than binding-pose prediction.

| PDB | Label chain | Format | Predicted sequence length |
|---|---|---|---:|
| [1RI8](https://www.rcsb.org/structure/1RI8) | A | VHH | 125 |
| [3K1K](https://www.rcsb.org/structure/3K1K) | D | VHH | 115 |
| [5MZV](https://www.rcsb.org/structure/5MZV) | D | VHH | 123 |
| [4KRL](https://www.rcsb.org/structure/4KRL) | A | VHH | 124 |
| [1ZVH](https://www.rcsb.org/structure/1ZVH) | B | VHH | 125 |
| [1QOK](https://www.rcsb.org/structure/1QOK) | A | scFv | 241 |
| [5JYL](https://www.rcsb.org/structure/5JYL) | B | scFv | 245 |
| [2GHW](https://www.rcsb.org/structure/2GHW) | B | scFv | 239 |
| [1X9Q](https://www.rcsb.org/structure/1X9Q) | A | scFv | 254 |
| [1NQB](https://www.rcsb.org/structure/1NQB) | A | Linkerless single-chain Fv / triabody subunit | 232 |

1NQB is an oligomeric stress control. Its individual domains can be accurate
while the relative arrangement of the two domains in an isolated-chain prediction
differs markedly from the experimental triabody. Domain framework accuracy is
therefore reported separately from whole-chain geometry. All global RMSDs are
retained in the JSON; a good local framework score does not validate assembly.

Three conditions use the same query and three prediction recycles:

- **No MSA:** query-only input, no templates.
- **Framework only:** the query remains complete; every homolog CDR and linker
  position is a gap. Only homolog framework residues remain.
- **CDRs retained:** the same homolog rows retain their CDR residues. This is
  called `full` in the JSON and is used only for known-sequence controls.

Each variable domain is searched independently. scFv homologs are interleaved,
with gaps in the other domain, rather than arbitrarily pairing a heavy-chain
homolog with a light-chain homolog. A3M insertion letters are removed in both
aligned conditions. Up to 1,024 rows, including the query, are retained; native
model-specific limits and subsampling still apply. The shared search cache,
provider identity, query sequences and alignment checksums are recorded.

## Results across eleven models

These are means over the ten constructs at matched seed **111**. Framework
pLDDT is the mean of Cα confidence values on the **0–100** scale. Accuracy is the
mean of each construct’s **worst independently aligned variable-domain framework
Cα RMSD**, in Å. This avoids hiding one failed scFv domain behind a correct one.
It does not measure VH/VL orientation or antigen docking.

| Native model | pLDDT: no MSA | Framework only | CDRs retained | RMSD: no MSA | Framework only | CDRs retained |
|---|---:|---:|---:|---:|---:|---:|
| `alphafold3` | 70.9 | 94.6 | 96.1 | 4.34 | 0.54 | 0.51 |
| `boltz2` | 95.8 | 95.8 | 96.0 | 0.55 | 0.52 | 0.51 |
| `chai1` | 93.7 | 94.0 | 94.0 | 0.61 | 0.55 | 0.55 |
| `esmfold2` | 94.4 | 94.4 | 93.1 | 0.53 | 0.52 | 0.52 |
| `esmfold2_fast` | 94.5 | 94.5 | 94.5 | 0.51 | 0.51 | 0.51 |
| `intellifold2` | 78.8 | 95.2 | 96.1 | 3.77 | 0.55 | 0.54 |
| `mol1` | 96.0 | 91.5 | 92.4 | 0.47 | 0.52 | 0.48 |
| `openbind0` | 50.9 | 94.4 | 95.8 | 10.04 | 0.60 | 0.55 |
| `opendde` | 92.0 | 94.3 | 95.1 | 0.60 | 0.53 | 0.52 |
| `protenix2` | 69.4 | 96.3 | 96.8 | 6.99 | 0.57 | 0.54 |
| `rosettafold3` | 81.2 | 88.5 | 89.8 | 3.11 | 0.57 | 0.57 |

**Full ESMFold2 uses `--exact` in all three conditions**, because its native fast
MSA path failed the [earlier structural controls](vhh-controls.md). Other models
use their native default fast precision. This is an accuracy comparison, not a
precision-matched speed benchmark. ESMFold2-fast is a separate model.

AF3 was additionally run at seeds **222 and 333**. Across all three seeds:

| Format | No-MSA framework pLDDT | Framework-only pLDDT | CDRs-retained pLDDT |
|---|---:|---:|---:|
| Five VHHs | 53.4 | 95.4 | 95.9 |
| Five scFv constructs | 88.6 | 93.9 | 96.5 |

Higher confidence is not the only benefit in the AF3 VHH controls: framework
geometry recovers against experimental coordinates. Other predictors already
fold these controls accurately without MSAs. Mol1 illustrates why increased
confidence cannot be assumed: adding framework MSAs lowers its mean confidence
while its local framework accuracy remains good.

## Stock upstream AF3 check

All ten controls were also predicted with their framework-only MSAs using the
stock Google DeepMind AF3 inference graph, existing authorized parameters,
three recycles, one diffusion sample and seed 111. Mean framework pLDDT is
**94.6**, consistent with the native CUDA result. Imported model/C++ source paths
and hashes are recorded. This confirms the qualitative framework-MSA result
without claiming complete numerical parity between implementations.

## The earlier 0.36 design

Four unchanged winners from the original CDR PercentX pilot were assessed with
and without framework-only MSA, both alone and with antigen, at seeds
111/222/333. Target MSAs are identical between holo conditions.

For **`esmfold2_fast-p100-s53`**, native AF3 at seed 111 reproduces the original
apo binder pLDDT of **0.3637**. Framework-only MSA raises it to **0.8354** for the
same sequence. Framework Cα pLDDT rises from **40.5 to 94.4**, and CDR Cα pLDDT
from **36.8 to 77.6**. Whole-binder values here are atom-weighted and normalized
to 0–1; the regional Cα values use 0–100. This is a prediction-input effect,
not evidence that the sequence itself became more stable or binds antigen.

## Matched design process

The comparison includes two VHH contexts and one scFv context:

- The bundled VHH scaffold and PD-L1, an unvalidated design fixture.
- The 1RI8 VHH scaffold and its cognate lysozyme antigen.
- The 5JYL scFv scaffold and its cognate P-cadherin fragment.

AF3 and Boltz2 each run both conditions at seeds **7, 11 and 53**, giving
**36 campaigns**. All CDR positions are mutable (`--cdr-percent-x 100`), while
framework, linker and terminal identities stay fixed. Every campaign uses eight
cycles and two native ABMPNN samples per cycle: **576 candidate assessments**,
including cached/repeated sequences. The CDR initialization mask seed remains
111; design seeds vary MPNN sampling. Public numerical filters are unchanged.

Every retained prediction input is checked: the query matches the current
candidate, homolog framework rows are unchanged, homolog CDR columns contain
only gaps, and protected sequence identities remain fixed. Target components
and target MSAs are identical between paired design arms.

Each run winner is selected by the design model’s highest ipTM before separate
assessment. All winners then receive **identical framework and target MSA
conditions**, including winners generated without a binder MSA. AF3 provides
reassessment; Chai1 is held out from optimization. Both assessors also predict
unmodified parent controls, and every winner receives apo and holo folds.

Mean ipTM over three run winners per arm:

| Design model | Scaffold / target | Binder MSA during design | Design-model ipTM | AF3 reassessment | Held-out Chai1 |
|---|---|---|---:|---:|---:|
| AF3 | Example VHH / PD-L1 | None | 0.618 | 0.638 | 0.626 |
| AF3 | Example VHH / PD-L1 | Framework | 0.830 | 0.836 | 0.840 |
| AF3 | 1RI8 VHH / lysozyme | None | 0.211 | 0.243 | 0.354 |
| AF3 | 1RI8 VHH / lysozyme | Framework | 0.479 | 0.438 | 0.428 |
| AF3 | 5JYL scFv / P-cadherin | None | 0.248 | 0.207 | 0.439 |
| AF3 | 5JYL scFv / P-cadherin | Framework | 0.562 | 0.366 | 0.619 |
| Boltz2 | Example VHH / PD-L1 | None | 0.901 | 0.595 | 0.693 |
| Boltz2 | Example VHH / PD-L1 | Framework | 0.910 | 0.304 | 0.758 |
| Boltz2 | 1RI8 VHH / lysozyme | None | 0.821 | 0.203 | 0.393 |
| Boltz2 | 1RI8 VHH / lysozyme | Framework | 0.848 | 0.238 | 0.400 |
| Boltz2 | 5JYL scFv / P-cadherin | None | 0.693 | 0.204 | 0.458 |
| Boltz2 | 5JYL scFv / P-cadherin | Framework | 0.695 | 0.181 | 0.426 |

AF3 optimization benefits in all three contexts by mean design and reassessment
scores, including the held-out Chai1 assessment. Individual seeds do not always
improve, and three replicates do not establish a general advantage. Boltz2 gives
mixed results: its PD-L1 framework-MSA winners improve under Chai1 but worsen
under AF3, and its scFv framework-MSA winners worsen under both assessors.

One winner, **`alphafold3-example-pdl1-framework-s7`**, passes the numerical
screen under both assessors: AF3 ipTM **0.8494**, Chai1 ipTM **0.9132**. Across
the 18 framework-MSA and 18 no-binder-MSA campaign winners, this is the only
winner passing either assessor’s full screen. None of the no-binder-MSA winners
pass. Sequences and all gate values are retained; a rejected generation candidate
is never relabelled as an originally accepted export.

Parent controls limit interpretation. The unchanged 1RI8/lysozyme pair passes
both reassessment screens (AF3 ipTM 0.8404; Chai1 0.8219). The unchanged 5JYL
scFv/P-cadherin pair does not (AF3 ipTM 0.2113; Chai1 0.6173), despite good
antibody folding confidence. Thus this scFv protocol does not provide a
calibrated docking-success test, and its failed design screens do not establish
nonbinding. Framework folding and docking remain separate questions.

The [JSON](antibody-msa-20261130.json) preserves all per-seed results, sequences,
original acceptance labels and reassessment gates. Numeric screening uses the
existing ipTM >0.8, complex pLDDT >0.8, apo binder pLDDT >0.8, apo/holo binder
RMSD <2.5 Å, Rg ≤20 Å and alanine fraction ≤0.2. A screen pass remains a
computational candidate, not experimental evidence of binding.

## Use in antibody PercentX design

`--framework-msa` accepts a parent-query A3M matching the full starting binder
sequence. The workflow removes homolog CDR residues and insertion letters, keeps
the protected framework evidence and refreshes the query for every candidate,
including initial X-masked folds, apo checks and exported designs. It rejects
sequence changes at columns carrying homolog information rather than silently
keeping stale conditioning. General multirow binder MSAs remain rejected during
design unless this explicit preparation route is used.

```sh
proteinhunters-generate --input antibody-targets.json --model alphafold3 \
  --binder-type antibody --cdr-positions 27-34,52-59,98-118 \
  --cdr-percent-x 100 --framework-msa parent.a3m \
  --mpnn-model abmpnn --mpnn-samples 2 --gpu 0 --output runs/framework-design
```

Those CDR intervals belong to the bundled VHH only. Use the correct intervals or
ANARCI auto-numbering for another antibody; scFvs require all six CDRs. The
source A3M must match the parent including any retained tags. Homolog columns
outside CDRs must refer to protected positions; the benchmark source alignments
also gap linkers and expression extensions explicitly. This option currently
applies to antibody **PercentX** generation. It does not change the default
single-sequence binder policy or automatically search every changing candidate.
Use `--exact` for full ESMFold2 with an MSA while its fast-path issue remains
unresolved.

## Reproduce

Preparation requires the antibody extra, HMMER and the native MSA search binary.
Prediction/design requires the separately obtained model and ABMPNN checkpoints.
Use new output directories and explicitly selected free GPUs.

```sh
python -m tools.prepare_antibody_msa --with-design-fixtures \
  --msa-cache /shared/proteinhunters/msa --output runs/antibody-panel
python -m tools.benchmark_antibody_msa --fixtures runs/antibody-panel/fixtures.json \
  --gpu 0 --output runs/antibody-controls
python -m tools.benchmark_antibody_msa --fixtures runs/antibody-panel/fixtures.json \
  --models alphafold3 --seeds 222,333 --gpu 0 --output runs/af3-extra-seeds

python -m tools.benchmark_framework_design --fixtures runs/antibody-panel/design-fixtures.json \
  --model alphafold3 --gpu 0 --output runs/design-af3
python -m tools.benchmark_framework_design --fixtures runs/antibody-panel/design-fixtures.json \
  --model boltz2 --gpu 0 --output runs/design-boltz2
python -m tools.assess_framework_design --fixtures runs/antibody-panel/design-fixtures.json \
  --runs runs/design-af3 runs/design-boltz2 --model chai1 --gpu 0 --output runs/assessment-chai1
# Repeat the assessment with --model alphafold3 and a new output directory.
```

The published [frozen control manifest](../examples/antibody-msa-controls.json)
contains query sequences, region masks, resolved experimental Cα coordinates and
MSA provenance without large raw alignments. On the validation host, exact
alignments and all native logs remain in the artifact directory recorded in the
JSON. The public provider’s default database is not immutable; reproducing old
MSA bytes requires the recorded cache or frozen run inputs.

These ten known structures can overlap model training data. Three design seeds
per scaffold and two design models provide limited evidence about sequence
quality, and confidence scales differ between predictors. The experiment
supports model- and format-specific use of framework MSAs, not a universal
default or an affinity claim. Raw results include failures and model disagreement.
Validation: **670 CPU tests passed, five opt-in tests skipped**; 21 targeted
framework/alignment/regional tests also passed on Python 3.9. The built wheel
imports and refreshes framework alignments without editable source. Re-running
the preparation command against the retained cache reproduced all ten control
alignments and all three design contexts’ alignment bytes exactly.
[Vector plot](assets/antibody-msa.svg).
