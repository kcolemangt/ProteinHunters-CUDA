# Antibody CDR PercentX comparison

**This pilot does not establish that high or low PercentX produces better
binders.** At 100%, both design models gave higher average best ipTM than at 25%,
but independent AF3 did not establish a consistently better setting or any
candidate passing its quality screen. The current CDR default remains 100%.

**Control follow-up:** the [all-model VHH audit](vhh-controls.md) found that this
query-only AF3 setting also gives low framework confidence for known experimental
VHHs and the unchanged parent. MSAs restore AF3 control accuracy, including in
stock upstream AF3. Failed pilot screens are therefore not calibrated evidence
of intrinsic design misfolding. The subsequent [framework-MSA study](antibody-msa.md)
reassesses four selected unchanged winners and runs new matched 100%-CDR design
campaigns. It does not repeat the full percentage sweep. The original numbers
below remain unchanged.

![Matched-seed antibody CDR PercentX comparison](assets/cdr-percentx.png)

## What was tested

The bundled 137-residue VHH scaffold and 114-residue PD-L1 target were used in
single-sequence target mode. The VHH–PD-L1 example is a design fixture, not a
validated binder–target ground truth. IMGT CDR sequence intervals were
`27-34,52-59,98-118`: 37 residues total. Framework identities were held fixed.

- PercentX settings: 25%, 50%, 75%, 100%.
- Five matched design seeds: 7, 11, 23, 37, 53; the antibody route derives its
  ABMPNN seed as `111 + 1000 * design_seed`.
- Two scoring models: Boltz2 and ESMFold2-fast; PercentX workflow.
- One design, eight cycles and two ABMPNN samples per cycle: **40 runs and
  640 candidate assessments**, including cached/repeated sequences.
- Three prediction recycles, public acceptance filters and apo checks enabled.
  All framework and protected-CDR identity checks passed.
- One A100 80 GB PCIe per model, physical GPUs 1 and 4; CUDA 12.8.

**Use `--cdr-percent-x`, not the general `--percent-x`, for this comparison.**
The antibody route replaces the general initialization with its CDR mask. At
lower CDR PercentX, unmasked original CDR residues also stay fixed throughout
MPNN redesign. This changes the allowed search space as well as the initial mask.
Rounding gives 9, 19, 28 and 37 mutable positions for these four settings.

The mask-selection seed is fixed at 111 in the current implementation. Different
MPNN seeds provide sequence-search replicates, not independent mask selections.
Masks at different percentages are not guaranteed to be nested.

## Results

Values below are means over five run winners. Each winner was selected using
highest **design-model ipTM**, before independent assessment. Rejected candidates
were eligible for assessment but were never relabelled as accepted designs.

| Design model | CDR PercentX | Mutable residues | Design-model best ipTM | Independent AF3 ipTM | Runs with an original accepted design | AF3 winner screens passed |
|---|---:|---:|---:|---:|---:|---:|
| `boltz2` | 25% | 9 | 0.810 | 0.118 | 0/5 | 0/5 |
| `boltz2` | 50% | 19 | 0.769 | 0.120 | 1/5 | 0/5 |
| `boltz2` | 75% | 28 | 0.820 | 0.211 | 0/5 | 0/5 |
| `boltz2` | 100% | 37 | 0.843 | 0.115 | 1/5 | 0/5 |
| `esmfold2_fast` | 25% | 9 | 0.470 | 0.116 | 0/5 | 0/5 |
| `esmfold2_fast` | 50% | 19 | 0.394 | 0.157 | 0/5 | 0/5 |
| `esmfold2_fast` | 75% | 28 | 0.456 | 0.152 | 0/5 | 0/5 |
| `esmfold2_fast` | 100% | 37 | 0.560 | 0.185 | 0/5 | 0/5 |

The original filters yielded accepted designs in one Boltz2 run at 50% and one
at 100%; other arms had none. These were **two unique accepted sequences** in
three export folders, because one sequence was exported twice. All three export
folders were independently refolded as a secondary check. Both unique sequences
failed the AF3 screen: ipTM 0.1845 and 0.0817, respectively. Duplicate exports do
not count as independent successes.

The primary AF3 assessment covered all 40 run winners plus the unmodified parent,
with both holo and apo folds, seed 111 and three recycles. None of the 40 winners
passed all independent thresholds. The parent also failed, with ipTM 0.114.
The secondary accepted-export check is separate from this winner-selection
protocol. These checks total 88 native AF3 holo/apo predictions.

AF3 screening used the existing numerical gates: ipTM > 0.8, complex pLDDT > 0.8,
apo pLDDT > 0.8, binder apo/holo RMSD < 2.5 Å, Rg ≤ 20 Å and alanine fraction
≤ 0.2. Passing a computational screen would still not establish binding.

## High versus low

For 100% versus 25%, the average design-model best ipTM rose by **0.032** for
Boltz2 and **0.090** for ESMFold2-fast. In the independent AF3 assessment, the
changes were **−0.003** and **+0.069**, respectively. The percentage giving the
highest independent mean differed: 75% for Boltz2-designed winners and 100% for
ESMFold2-fast-designed winners. Their absolute AF3 confidence remained low.

Higher settings permitted substantially more substitutions: the mean winner
changed about 31–32 CDR residues at 100%, versus about 7 at 25%. This measures
sequence exploration, not improved affinity. Lower values preserve more of the
starting CDR sequence by construction.

There is no basis here for replacing the global default or claiming a universal
winner. Model disagreement and the AF3 positive-control failure limit interpretation
of the modest rise in design-model confidence. A broader comparison should include
validated antibody–target pairs, target MSAs, multiple frameworks and mask
selections, and independent experimental assessment.

The [JSON record](cdr-percentx-20261129.json) contains every seed-level result,
sequences, independent metrics, paired differences and exploratory bootstrap
intervals. The run is the statistical unit; the 640 candidate assessments are
not 640 independent replicates. Five seed pairs provide limited uncertainty
estimation, and the bootstrap intervals do not establish generalization across
targets. Model confidence scales are not calibrated against one another.

## Reproduce

Requires the native predictors, model checkpoints and separately supplied
ABMPNN weights. The benchmark used the native `abmpnn.bin`; its SHA-256 and the
package/native source identities are recorded in the JSON. Checkpoints are not
included in the repository. All commands create new directories.

```sh
# Run sequentially, or concurrently on the two explicitly chosen free GPUs.
python -m tools.benchmark_cdr_percentx --model boltz2 --gpu 1 --output runs/cdr-boltz2
python -m tools.benchmark_cdr_percentx --model esmfold2_fast --gpu 4 --output runs/cdr-ef2fast

# Blind assessment of every run winner and the original parent.
python -m tools.report_cdr_percentx --runs runs/cdr-boltz2 runs/cdr-ef2fast \
  --gpu 4 --output runs/cdr-independent

# Optional plot dependency; GPU workflows do not require Matplotlib.
uv run --no-project --with matplotlib python tools/render_cdr_percentx.py \
  --report runs/cdr-independent/report.json
```

For the secondary accepted-design check, pass each path listed in a generation
summary's `exports` to `proteinhunters-predict --model alphafold3 --role independent
--seed 111 --recycles 3`, using repeated `--design` flags and a new `--output`.
The public JSON preserves these secondary results separately. The raw run and
prediction logs remain at the validation-host artifact directory recorded there.
[Download the vector plot](assets/cdr-percentx.svg).
