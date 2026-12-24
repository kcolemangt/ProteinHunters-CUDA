# ProteinHunters-CUDA Native Overlay

This directory contains **only** the C++/CUDA additions and patches that
ProteinHunters-CUDA applies on top of upstream
[`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) and
[`sokrypton/colabfold-cpp`](https://github.com/sokrypton/colabfold-cpp).

No upstream `colabfold-cuda` or `colabfold-cpp` files are duplicated in this
repository. During installation (`sh tools/setup.sh` or
`python tools/prepare_native.py --fetch`), setup clones the exact pinned public
upstream commits recorded in [`../upstream.json`](../upstream.json) into
gitignored `native/colabfold-cuda/`, applies `cuda.patch` and `cpp.patch`,
copies `files/`, and verifies the resulting Git tree hash before building.

## Contents

- `files/grad/` — Resident CUDA sequence-design backpropagation workers
  (`design_server.cu`, `ef2_design_server.cu`), distogram contact loss,
  portable distance restraints, detached recycle state, and CUDA unit tests.
- `files/mpnn/` — Native CUDA `cf-mpnn` (ProteinMPNN, SolubleMPNN, LigandMPNN,
  ABMPNN, NAMPNN) and checkpoint converter.
- `files/allatom/src/design_soft.cuh` — Soft-sequence Gumbel input support (mapped to upstream's all-atom `src/design_soft.cuh` during setup).
- `files/cpp/featurise/retained_input.h` — Server input retention helper.
- `cuda.patch` & `cpp.patch` — Minimal hooks into upstream `colabfold-cuda` and
  `colabfold-cpp` (cyclic relative positional encoding, soft-sequence input,
  resident feature refresh, and design-feature export).
