# ProteinHunters-CUDA

![ProteinHunters-CUDA](docs/assets/x/proteinhunters-banner.jpeg)

CUDA-native binder design toolkit for [Protein-Hunter](https://github.com/yehlincho/Protein-Hunter)
(`cycling`) and [BoltzDesign1](https://github.com/yehlincho/BoltzDesign1) (`hallucination`),
supporting **11 open structure prediction models** as interchangeable designers and validators on top of
[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) by
[Sergey Ovchinnikov](https://github.com/sokrypton). Experimental alpha `0.1.0a1`.

[Install](#install) · [Quick start](#quick-start) · [Models & modalities](#supported-models--modalities) ·
[Options at a glance](#options-at-a-glance) · [Speed & results](#speed--benchmarks) ·
[Skills guide](skills/proteinhunters-cuda/SKILL.md) · [Docs](docs/usage.md)

![Speed comparison vs public repositories and 11 open models](docs/assets/x/fig1-speed-and-9models.png)

## Install

Requires Linux, Python 3.9+, Git, an NVIDIA GPU, CUDA Toolkit 12.6+, and a C++17 compiler
(`CUDA_HOME`, `PH_CXX`, `CUDA_ARCHS`).

```sh
git clone https://github.com/yehlincho/ProteinHunters-CUDA.git
cd ProteinHunters-CUDA
sh tools/setup.sh --skip-build && . .venv/bin/activate
sh tools/build_native.sh && sh tools/build_gradients.sh
python tools/fetch_weights.py --model all --weights-root ./weights   # or e.g. --model boltz2,opendde
sh tools/setup_mpnn.sh
proteinhunters-doctor --model boltz2 --gpu 0
```

Setup clones pinned upstream [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) (`7d04df16`) +
[colabfold-cpp](https://github.com/sokrypton/colabfold-cpp) (`d43043f3`) into `native/colabfold-cuda/`
and applies our minimal [`native_overlay/`](native_overlay/) extensions (`grad/`, native `cf-mpnn`,
cyclic relpos, soft input). Weights are fetched separately under their
[upstream terms](https://github.com/sokrypton/colabfold-cuda/blob/7d04df1612aaa263fe1084a939ffab071c21210f/README.md#weights-and-their-terms).
See [configuration](docs/configuration.md) and [notices](docs/notices.md).

## Quick start

Use a fresh `--output` directory per run. Target protein MSAs are fetched and cached automatically
(`--msa-mode single` skips MSA search).

```sh
TARGET='FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK'

# 1. Protein-Hunter cycling (default: 8 cycles, draw 8 MPNN -> refold top 2)
proteinhunters-generate --target-seq "$TARGET" --binder-length 120 \
  --workflow cycling --model boltz2 --cycles 8 --designs 3 --gpu 0 \
  --output runs/pdl1-cycling

# 2. BoltzDesign1 hallucination (50 steps default, 2.4x faster; pass --hallucination-steps 125 for full length)
proteinhunters-generate --target-seq "$TARGET" --binder-length 120 \
  --workflow hallucination --hallucination-recipe tuned \
  --model boltz2 --designs 3 --gpu 0 --output runs/pdl1-halluc

# 3. Quick hybrid (30 hallucination steps + 4 MPNN/refold cycles; add --no-fix-interface for 10+4 soft or ligand pocket redesign)
proteinhunters-generate --ligand-ccd SAM --binder-length 150 \
  --workflow hallucination --hallucination-recipe tuned \
  --hallucination-steps 30 --cycles 4 --model boltz2 --designs 3 --gpu 0 \
  --output runs/sam-hybrid

# 4. Antibody VHH CDR redesign (AbMPNN default; use --framework-template parent.pdb or --no-framework-template)
proteinhunters-generate --target-seq "$TARGET" --binder-type antibody \
  --binder-seq "$VHH_SEQ" --cdr-positions 26-33,51-58,97-109 --framework-template parent.pdb \
  --workflow cycling --model boltz2 --cycles 8 --designs 3 --gpu 0 --output runs/pdl1-vhh

# 5. Cyclic peptide binder (samples lengths 8-18 per design with warm GPU weights)
proteinhunters-generate --target-seq "$TARGET" --binder-length 8-18 --cyclic \
  --workflow cycling --model boltz2 --cycles 8 --designs 5 --gpu 0 --output runs/pdl1-cyclic

# 6. DNA/RNA target binder or 4-nt RNA/dsDNA aptamer (cycling or hallucination)
proteinhunters-generate --nucleic-seq "GGCCAGAUUGAGCCUGGGAGCUCUCUGGCC" --nucleic-type rna \
  --binder-length 100 --workflow cycling --model opendde --designs 3 --gpu 0 --output runs/rna-target
proteinhunters-generate --target-seq "$TARGET" --binder-type rna --binder-length 25 \
  --workflow hallucination --hallucination-steps 50 --cycles 1 --model boltz2 --gpu 0 --output runs/rna-aptamer

# 7. Refine an existing binder sequence (or partially masked X sequence)
proteinhunters-generate --target-seq "$TARGET" --binder-seq "$YOUR_BINDER_SEQ" \
  --workflow cycling --model boltz2 --cycles 8 --designs 3 --gpu 0 \
  --output runs/pdl1-refine

# 8. Alternate 2 complementary models each cycle (+30% unique 3D folds/GPU-hour)
proteinhunters-generate --target-seq "$TARGET" --binder-length 120-150 \
  --workflow cycling --model boltz2 --cycle-models boltz2,protenix1 \
  --cycles 8 --designs 5 --gpu 0 --output runs/pdl1-alternating

# 9. Multi-validator consensus check + literature success-rate presets
proteinhunters-predict --design runs/pdl1-cycling/exports/design-000 \
  --models opendde,boltz2,rosettafold3 --output runs/consensus-validation
python -m proteinhunters.success_rate runs/pdl1-cycling   # tuned, bindcraft, protein-hunter, rfdiffusion-strict, ipsae-protein, ligand-pocket, antibody-cdr
```

Preview any example without a GPU: `python examples/run_proteinhunters.py --dry-run NAME`
(run without arguments to list all examples).

## Supported models & modalities

Two design methods: **Cycling** (`--workflow cycling`, with Cycle-0 initialization
`--cycling-init {percent_x,gumbel,gaussian}` — default masked `X`, `gumbel` softmax profile for
higher Foldseek diversity, or `gaussian` soft logits; shorthand `--workflow gumbel`) and
**Hallucination** (`--workflow hallucination`, BoltzDesign1 distogram backprop; combine with
`--cycles 4 --no-fix-interface` for quick protein hybrid). Run
`proteinhunters-doctor --list-models` for exact runtime gates. `--cyclic` is enabled only on models
verified to close the N–C macrocycle bond (`< 2.0 Å`).

| Model | Cycling (`%X`) | Cycling (`Gumbel`/`Gaussian`) | Hallucination | Protein | Small molecule | DNA / RNA target | Antibody CDR | Cyclic peptide (`N–C < 2 Å`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `boltz2` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `opendde` *(default validator)* | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `openbind0` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `intellifold2` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `rosettafold3` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `openfold3` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `protenix1` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `mol1` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ *(bond)* |
| `chai1` | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `esmfold2` | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ *(seq-only)* | ✓ *(bond)* |
| `esmfold2_fast` | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ *(seq-only)* | ✓ *(bond)* |

ProteinHunters-CUDA applies a uniform cycling / hallucination recipe across all 11 open models and
does **not** run Biohub's own ESMFold2 design pipeline. If you want to use Biohub's native ESMFold2
design pipeline, please use the original Biohub repository directly.

## What you can design

| Design | Key flags | Example |
|---|---|---|
| Protein binder (single / multimer) | `--target-seq` *(repeatable or `A:B`)*, `--binder-length 120-150` | `protein_binder`, `multimer_target` |
| Small-molecule binder | `--ligand-ccd` or `--ligand-smiles` | `small_molecule` |
| DNA / RNA target binder & aptamers | `--nucleic-seq` + `--nucleic-type dna\|rna`, `--binder-type dna\|rna` *(cycling & 4-nt hallucination)* | `dna_target`, `rna_target` |
| Antibody VHH & scFv CDR redesign | `--binder-type antibody`, `--cdr-positions`, `--framework-template` | `antibody_cdr` |
| Cyclic peptide binder (fixed or range) | `--cyclic`, `--binder-length 8-18` *(warm GPU weights, no reload)* | `cyclic` |
| Constrained / multi-target binder | `--motif-structure`, `--contact`, `--pocket`, `--target-objective` | `motif_scaffold`, `dual_target`, `bispecific` |
| Refine an existing binder | `--binder-seq` | `refine_binder` |

Preview any example without a GPU: `python examples/run_proteinhunters.py --dry-run NAME`.

## Options at a glance

Run `proteinhunters-generate --help` for common options or `--help-all` for every flag.
See the [skills guide](skills/proteinhunters-cuda/SKILL.md) and [conditioning guide](docs/conditioning.md)
for full modality recipes.

| Choice | Option | Default / Notes |
|---|---|---|
| **Method** | `--workflow` (`cycling` or `hallucination`) | `cycling` *(default)* |
| **Cycling init** | `--cycling-init` (`percent_x`, `gumbel`, `gaussian`) | `percent_x` *(masked `X`; `gaussian` boosts fold diversity & yield)* |
| **Designer** | `--model`, `--cycle-models` | Any of the 11 open models; pass `--cycle-models M1,M2` to alternate models each cycle |
| **Target** | `--target-seq`, `--ligand-ccd`, `--ligand-smiles`, `--nucleic-seq`, `--nucleic-type` | Required (at least one) |
| **Binder / Refine** | `--binder-length` (`N` or `MIN-MAX`), `--binder-seq`, `--binder-type`, `--cyclic` | `--binder-type protein`; pass `--binder-seq` to refine an existing design; ranges like `120-150` (minibinders) or `8-18` (cyclic peptides) sample per design with warm GPU weights |
| **Sequence designer** | `--mpnn-model` (`auto`, `soluble_mpnn`, `abmpnn`, `ligand_mpnn`, `protein_mpnn`) | `auto` selects `abmpnn` for antibodies (falls back to `soluble_mpnn` if `abmpnn` weights are not installed), `ligand_mpnn` for ligands, `na_mpnn` for DNA/RNA, `soluble_mpnn` for proteins |
| **Antibody CDR** | `--cdr-positions`, `--framework-template` | Framework templated, CDRs single-seq, CDR-only contact loss in hallucination (supports VHH & 6-CDR scFv) |
| **Partial diffusion** | `--partial-diffusion-structure`, `--partial-diffusion-t` | Remodel an existing PDB/mmCIF scaffold on Cycle 0 starting from noise fraction `t` in `(0, 1]` (default `0.5`; smaller stays closer to seed) |
| **Budget** | `--designs`, `--cycles`, `--mpnn-draws`, `--mpnn-samples` | `2` designs · `8` cycles · `8` draws → top `2` refolded (use `--cycles 0` for pure hallucination with zero MPNN) |
| **Hallucination / Hybrid** | `--hallucination-recipe`, `--hallucination-steps`, `--hallucination-lr`, `--no-fix-interface` | `50` steps default (`125` for full BoltzDesign1; `30` + `--cycles 4` for 3-stage hybrid; `10` + `--cycles 4 --no-fix-interface` for pure-soft; `--binder-length 180 --hallucination-contacts 6 --hallucination-steps 30 --cycles 4 --no-fix-interface` for deep small-molecule pockets); pass `--hallucination-recipe tuned` for per-model tuned protein/ligand settings (omit for generic defaults on antibodies & DNA/RNA) |
| **Success presets** | `python -m proteinhunters.success_rate <run_dir>` | Evaluates `tuned` (default), `protein-hunter`, `bindcraft`, `rfdiffusion-strict`, `ipsae-protein`, `ligand-pocket` (buried SASA), and `antibody-cdr` (majority CDR contacts) |
| **Runtime** | `--msa-mode`, `--exact`, `--seed`, `--gpu`, `--output` | Target MSA auto-cached, mixed precision, seed `0`, GPU `0` |

*Multi-validator & rotation:* pass `--cycle-models M1,M2,...` during generation or
`proteinhunters-predict --models M1,M2,...` for consensus validation (default validator: `opendde`).

<details>
<summary><b>Clearer option aliases &amp; acceptance thresholds</b></summary>

Every alias sets the same value as its older flag (`--help-all` lists them side by side):

| Clearer name | Older name | Clearer name | Older name |
|---|---|---|---|
| `--num-designs` | `--designs` | `--optimization-steps` | `--hallucination-steps` |
| `--redesign-cycles` | `--cycles` | `--learning-rate` | `--hallucination-lr` |
| `--candidates-per-cycle` | `--mpnn-samples` | `--optimizer` | `--hallucination-optimizer` |
| `--candidate-draws` | `--mpnn-draws` | `--initialization-mode` | `--hallucination-initialization` |
| `--initial-mask-percent` | `--percent-x` | `--initialization-scale` | `--gumbel-scale` |
| `--full-precision` | `--exact` | `--recipe` | `--hallucination-recipe` |
| `--refold-recycles` | `--generation-recycles` | | |

**Default `tuned` acceptance gate:** Holo `ipTM ≥ 0.70`, apo binder `pLDDT ≥ 0.70`,
apo/holo Cα `RMSD ≤ 3.5 Å`, apo & holo `Rg < 18.5 Å` (override via `--high-iptm-threshold`,
`--high-plddt-threshold`, `--apo-rmsd-threshold`, `--apo-plddt-threshold`, `--binder-rg-threshold`).
Uses native `cf-mpnn` automatically (`--no-mpnn-native` forces Torch).

</details>

## Speed & benchmarks

Same NVIDIA A100 80 GB PCIe, fixed 286-residue input (public FP32 repos vs. ProteinHunters-CUDA
native mixed folding / BF16 design; [full per-model timings](docs/performance.md)):

| Implementation | Model | Warm prediction | 1-step forward + backward | Speedup |
|---|---|---:|---:|---|
| Public Protein-Hunter | Boltz2 | 15.65 s | — | 1.0× |
| Public BoltzDesign1 | Boltz1 | 11.72 s | 4.02 s | 1.0× |
| **ProteinHunters-CUDA** | **Boltz2 (mixed / BF16)** | **1.22 s** | **0.69 s** *(no-cache: 0.90 s · FP32: 3.34 s)* | **12.8×** fold · **5.8×** step |

**Default compact activation reuse (`--hallucination-activation-cache-mb auto`):** Zero-recycle
all-atom hallucination automatically reuses compact forward activations within
`min(48 GiB, 60% free VRAM)` (always reserving ≥ 12 GiB free; pass `0` to disable). On an A100
80 GB at 234 residues (BF16, exact `loss_diff = 0.0`), this speeds up 1-step backprop by
**1.43–1.46×** on `boltz2`, `openbind0`/`openfold3`, `protenix1`, and `rosettafold3`, **1.27×**
on `chai1`, **1.19×** on `opendde`, and **1.08–1.13×** on `mol1`/`intellifold2`. Multi-design
hallucination campaigns (`--designs N`) also keep `design_server` and prepared features resident
across designs (`ResidentHallucinationPool`), eliminating per-design cold-start overhead (**1.50×**
faster on Designs `1..N-1` in a 3-design 20-step Boltz-2 benchmark).

See [docs/performance.md](docs/performance.md) for per-model timings across all 11 open models,
generated design galleries across all modalities, and hybrid hallucination + cycling benchmarks.

## Outputs & tests

Each run writes `summary.json`, `exports/design-NNN/` (accepted designs), `campaign/summary_all_runs.csv`,
and per-candidate `metrics.json` + `holo.cif`.

```sh
python -m pytest -q -rs
ruff check src tests tools examples && ruff format --check src tests tools examples
proteinhunters-doctor --list-models
```

## References

- **Protein-Hunter (`cycling`):** [github.com/yehlincho/Protein-Hunter](https://github.com/yehlincho/Protein-Hunter)
- **BoltzDesign1 (`hallucination`):** [github.com/yehlincho/BoltzDesign1](https://github.com/yehlincho/BoltzDesign1)
- **BindCraft2:** [github.com/PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2)
- **Native CUDA backend:** [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) & [colabfold-cpp](https://github.com/sokrypton/colabfold-cpp) by [Sergey Ovchinnikov](https://github.com/sokrypton)
- **Sequence redesign:** [LigandMPNN](https://github.com/dauparas/LigandMPNN) & [NA-MPNN](https://github.com/baker-laboratory/NA-MPNN) (DNA/RNA binder sequence design)
- **3D molecular rendering:** [mol_blender](https://github.com/magnusbauer/mol_blender) (Blender + Molecular Nodes)

MIT licensed Python package; native source and weights retain their own terms.
[Source pins](upstream.json) · [Notices](docs/notices.md) · [Usage](docs/usage.md) ·
[Issues](https://github.com/yehlincho/ProteinHunters-CUDA/issues).
