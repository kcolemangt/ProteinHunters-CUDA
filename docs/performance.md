# Performance measurements

Recorded measurements on an NVIDIA A100 80 GB PCIe across the 11 open structure models
and against clean checkouts of the public Protein-Hunter and BoltzDesign1 repositories.
See [README](../README.md) for current defaults.

## Recorded December 23 native measurements

Measured across the 11 open models on an idle A100 80 GB PCIe with a 1 s foreign-process
monitor (zero contention observed) using a fixed 234-residue input (120-residue binder +
114-residue PD-L1 with supplied MSA; SHA-256
`e965d9865b1fd81b0dfa2e24ebf0dc9e2b415cf630259c6ae6f93b259457eb24`).

- **Revisions:** pinned native tracking upstream `colabfold-cuda f02dd10e`, `colabfold-cpp 8ac497b1`.
- **Warm full prediction:** Median and range of 3 requests after 1 untimed warm-up (mixed
  folding compute, 3 recycles, 200 diffusion steps, 1 sample, seed 1; includes featurization,
  queue time, and output I/O; excludes weight loading and network MSA search).
- **Hallucination 1 step (resident design call):** Median and range of 5 calls after a separate
  warm-up (BF16, 0 recycles, TF32 disabled, activation cache 0; `cf-af3`-family uses CUDA
  graphs, ESMFold2 calls do not; forward + backward covers the full structure/distogram trunk
  and sequence-gradient backpropagation; excludes loading, graph construction, featurization,
  diffusion, language-model refresh, and optimizer updates).

| Model | Warm full prediction (s) | Hallucination 1 step: forward (s) | Hallucination 1 step: forward + backward distogram (s) |
|---|---:|---:|---:|
| `esmfold2_fast` | 0.714 (0.712–0.764) | 0.101 (0.101–0.101) | 0.399 (0.399–0.402) |
| `esmfold2` | 0.897 (0.885–0.898) | 0.210 (0.209–0.212) | 0.813 (0.811–0.814) |
| `openfold3` | 0.981 (0.976–1.007) | 0.151 (0.150–0.151) | 0.508 (0.507–0.508) |
| `rosettafold3` | 1.007 (1.005–1.008) | 0.170 (0.169–0.170) | 0.572 (0.572–0.573) |
| `openbind0` | 1.011 (1.007–1.058) | 0.151 (0.150–0.152) | 0.510 (0.509–0.510) |
| `protenix1` | 1.011 (0.979–1.016) | 0.155 (0.155–0.156) | 0.526 (0.525–0.527) |
| `chai1` | 1.108 (1.107–1.108) | 0.309 (0.308–0.309) | 1.027 (1.027–1.028) |
| `boltz2` | 1.189 (1.108–1.213) | 0.199 (0.198–0.199) | 0.673 (0.673–0.675) |
| `mol1` | 1.861 (1.860–1.862) | 0.399 (0.398–0.401) | 1.341 (1.339–1.341) |
| `opendde` | 2.115 (2.112–2.117) | 0.460 (0.457–0.500) | 1.532 (1.531–1.533) |
| `intellifold2` | 2.412 (2.409–2.413) | 0.714 (0.713–0.717) | 2.343 (2.340–2.353) |

## Same-input comparison with public repositories (December 2)

Clean public checkouts:
[Protein-Hunter `a3e048e`](https://github.com/yehlincho/Protein-Hunter/commit/a3e048e96c93953f022d15a4d35cd744b7e39e41)
and
[BoltzDesign1 `31aeedd`](https://github.com/yehlincho/BoltzDesign1/commit/31aeedd7f187ba88dd9e92514070aee13381cb93).
Same A100 80 GB PCIe, fixed 286-residue query-only input (32-residue binder + two protein
targets of 114 and 140 residues), three prediction recycles, 200 diffusion steps, and one
sample. Public implementations retain their original FP32 code; ProteinHunters-CUDA prediction
uses native mixed precision.

| Implementation | Model | First prediction, including load (s) | Warm full prediction (s) | Forward (s) | Forward + backprop (s) |
|---|---|---:|---:|---:|---:|
| Public Protein-Hunter | `boltz2` | 41.689 | 15.648 | N/A | N/A |
| Public BoltzDesign1 | `boltz1` | 46.237 | 11.718 | 1.130 | 4.023 |
| ProteinHunters-CUDA, FP32 design | `boltz2` | 4.776 | 1.223 | 0.963 | 3.338 |
| ProteinHunters-CUDA, BF16 design | `boltz2` | Same prediction path | Same prediction path | 0.267 | 0.903 |

On this input, ProteinHunters-CUDA ran warm prediction **12.8× faster** than public
Protein-Hunter and **9.6× faster** than public BoltzDesign1, and its BF16 forward + backward
distogram step ran **4.5× faster** than BoltzDesign1's FP32 step.

## Default compact activation reuse across all-atom models (`auto`)

`--hallucination-activation-cache-mb` defaults to `auto` for zero-recycle all-atom
backpropagation (pass `0` to disable and force full recomputation; `esmfold2` /
`esmfold2_fast` and `recycles > 0` automatically resolve `auto` to `0`). In `auto` mode,
`design_server` budgets up to `min(48 GiB, 60% of free VRAM)` while always reserving at least
12 GiB free, and drops 5 weight-gradient-only tensors (`xn`, `act`, `og`, `cn`) into scratch
when weights are frozen (~15% less cache VRAM than uncompacted saves).

Measured on A100 80 GB PCIe, BF16, zero design recycles, CUDA graphs, fixed 234-residue input
(120-residue binder + 114-residue PD-L1, 5 warm steps after 2 untimed warm-ups, exact
`loss_diff = 0.0` across models):

| Model | Blocks cached (`auto`) | Retained VRAM | Step speedup (`cache=0` → `auto`) | Grad cosine |
|---|---|---:|---:|---:|
| `boltz2` | 64/64 Pairformer + 4/4 MSA | 39.8 GiB | **1.46×** (`0.658 s → 0.451 s`) | `0.999978` |
| `openbind0` (`openfold3`) | 48/48 Pairformer + 4/4 MSA | 33.5 GiB | **1.45×** | `0.999965` |
| `protenix1` | 48/48 Pairformer + 4/4 MSA | 33.5 GiB | **1.43×** (`0.368 s` vs `0.526 s` idle baseline) | `0.999976` |
| `rosettafold3` | 48/48 Pairformer + 4/4 MSA | 35.5 GiB | **1.43×** (`0.400 s` vs `0.572 s` idle baseline) | `0.999933` |
| `chai1` | 30/48 Pairformer + 4/4 MSA | 36.5 GiB | **1.27×** | `0.999995` |
| `opendde` | 19/48 Pairformer + 4/4 MSA | 39.9 GiB | **1.19×** (`1.503 s → 1.267 s`) | `0.999867` |
| `mol1` | 15–16/48 Pairformer + 4/4 MSA | 35.4–36.9 GiB | **1.03–1.13×** | `0.999984` |
| `intellifold2` | 6–7/48 Pairformer + 4/4 MSA | 32.8–35.1 GiB | **1.08–1.10×** | `0.999873` |

### Multi-design resident hallucination worker (`ResidentHallucinationPool`)

For multi-design hallucination campaigns (`--designs N`) sharing identical prepared features,
`proteinhunters-generate` keeps the prepared feature batch and warm `design_server` process
resident across designs (avoiding repeated `af3-featurise`, weight loading, cuBLASLt
autotuning, arena mapping, and CUDA Graph capture). Measured on A100 80 GB (Boltz-2, 234
residues, 20 steps, 3 designs, `--activation-cache-mb=auto`):

| Mode | Design 0 (s) | Design 1 (s) | Design 2 (s) | Total (s) | Designs 1–2 speedup | Total speedup |
|---|---:|---:|---:|---:|---:|---:|
| Fresh worker per design | 43.88 | 44.53 | 45.56 | 133.97 | 1.00× | 1.00× |
| **Resident worker pool** | 44.13 | **29.72** | **30.40** | **104.47** | **1.50×** | **1.28×** *(scales toward ~1.43× at 10 designs)* |

*(Earlier Boltz-2-only scaling check with a 60 GiB cache on A100 80 GB, BF16, zero design
recycles, five warm CUDA-graph calls:)*

| Total residues | Backward before (s) | Backward with reuse (s) | Backward ratio | Forward + backward before (s) | Forward + backward with reuse (s) | GPU memory before / with reuse (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 286 | 0.656 | 0.431 | 1.52× | 0.909 | 0.694 | 10,444 / 69,932 |
| 382 | 1.161 | 0.943 | 1.23× | 1.607 | 1.399 | 15,988 / 74,700 |
| 510 | 2.159 | 1.991 | 1.08× | 2.969 | 2.813 | 24,874 / 67,440 |

## Public Protein-Hunter full-run workflow comparison

Reference: [Protein-Hunter](https://github.com/yehlincho/Protein-Hunter), `boltz_ph`, compared
with ProteinHunters-CUDA `cycling` (`percent_x`). Both use Boltz-2, PD-L1, eight cycles, two
MPNN samples per cycle, three recycles, no MSA, and no independent validator.

| Binder | Measured phase | ProteinHunter (s) | ProteinHunters-CUDA (s) | Recorded ratio |
|---|---|---:|---:|---:|
| 20 residues | Median cycle | 122.1 | 1.93 | 63.3× |
| 20 residues | Whole run (8 cycles) | 1,036.2 | 20.0 | 51.8× |
| 120 residues | Median cycle | 347.7 | 2.10 | 165.6× |
| 120 residues | Whole run (8 cycles) | 2,671.3 | 21.7 | 123.1× |

## Generated designs across 4 modalities

![Generated designs across Protein, Antibody CDR, Cyclic Peptide, and Small-Molecule binders](assets/x/fig7-generated-designs.png)

## Quick hallucination + cycling across open models

![Quick Hallucination + Cycling vs. Baselines](assets/x/fig9-hybrid-hallucination-cycling.png)

