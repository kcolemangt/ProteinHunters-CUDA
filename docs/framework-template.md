# Antibody design with a masked framework template

Antibody PercentX design defaults to **single-sequence antibody input plus a fixed
framework structural template**, while redesigning the CDRs. This is separate
from the [framework-MSA option](antibody-msa.md). Supplying framework coordinates
does not require supplying homologous antibody sequences.

Supply the parent coordinates with `--framework-template`; missing coordinates
produce a clear error before GPU startup. `--no-framework-template` explicitly
selects ordinary single-sequence antibody design without the framework prior.
Supplying `--framework-msa` explicitly selects framework-MSA design; add a
framework template as well only when intentionally testing the combination.
Protein-binder and gradient-workflow defaults are unchanged.

The runnable VHH example uses the bundled `examples/design/vhh-framework.cif`,
a predicted unmodified-parent framework with CDR atoms and terminal extensions
removed. It is an illustrative scaffold, not an experimentally validated binder.
Use coordinates matching your own parent sequence for other antibodies.

The completed [nine-model paired design study](framework-template-design.md)
extends the execution checks below to 162 campaigns and two common AF3 assessment
protocols. Gains are model-dependent and high-score counts change little overall.
The [AF3 validation comparison](antibody-template-choices.md) changes only the
validator template on identical sequences: framework confidence improves across
all nine designer groups, and both experimental parent frameworks become more accurate.

```sh
proteinhunters-generate --model alphafold3 --workflow percent_x \
  --input parent-and-target.json --binder-type antibody \
  --cdr-percent-x 100 \
  --framework-template parent.pdb --framework-template-chain H \
  --mpnn-model abmpnn --cycles 8 --mpnn-samples 2 \
  --output runs/framework-template
```

The input JSON contains the complete parent antibody sequence as protein chain A,
followed by the target components. The template-chain flag names the antibody
chain **in the supplied structure**, which can have a different name. CDR ranges
are detected with the optional ANARCI installation, or supplied explicitly with
`--cdr-positions` as 1-based sequence positions. Their definition determines both
which residues can change and which coordinates are withheld.

The antibody has no homologous MSA by default. Any supplied antigen MSA remains
unchanged. `--framework-msa` can be added explicitly to test the combination;
the template option does not enable MSA search for the antibody.

## What is supplied to the predictor

The parent sequence is aligned to the selected template chain once, before
redesign. Aligned non-CDR framework identities must agree with the parent.
Missing template residues remain untemplated rather than shifting subsequent
indices. Standard amino acids and finite coordinates are required.

The builder creates a fresh single-chain mmCIF containing **only retained
framework atoms**. CDR atoms, other chains and source metadata are absent. Sparse
query indices map framework residues to compact template indices, leaving CDR
positions unmapped. This template remains fixed during initial masking, every
redesign cycle, apo checks and accepted-design exports. Query CDR sequences change
without supplying their previous coordinates as a template.
The template is a conditioning input, not a hard coordinate constraint: predicted
framework coordinates can still relax, while framework sequence identities stay fixed.

By default all aligned non-CDR positions are eligible for templating. To exclude
scFv linkers, terminal tags or other extensions, set
`--framework-template-positions` to the antibody-domain spans in the **query**,
for example `1-118,133-245` for a query whose domains occupy those ranges. CDRs
are excluded even if the selected spans include them. These example positions
are not transferable to a different sequence.

`configuration.json` records source and masked-template hashes, the source chain,
alignment CIGAR, mapped query positions and withheld positions. Debug retention
also preserves actual prediction inputs. Targets and acceptance thresholds are
unchanged.

This option currently requires `--binder-type antibody --workflow percent_x`.
It refuses `--cycle-template`, which would reintroduce predicted CDR coordinates.
Arbitrary binder templates in input JSON remain rejected during generation.

## Qualified native folding backends

Framework geometry was checked on all eleven model IDs. Nine native folding
backends respond to it:

`alphafold3`, `boltz2`, `rosettafold3`, `opendde`, `protenix2`,
`intellifold2`, `openbind0`, `mol1`, and `chai1`.

`esmfold2` and `esmfold2_fast` do not consume structural templates in the pinned
companion trunk. The new option refuses them, including when requested as cycling
models. Use `--no-framework-template` explicitly for their single-sequence antibody
PercentX route. Native folding support here does not imply template support in gradient
hallucination; those are separate integrations.

Each qualified backend predicted native 1RI8 VHH without antibody MSA under three
conditions: no template, a masked experimental framework template, and the same
masked template with coordinates scaled by 1.5. Seeds, sequences and inference
budgets stayed identical. All nine changed their predicted geometry between the
two template conditions. The distorted input is a feature-consumption control,
not a plausible design or a test of binding quality.

For AF3, adding the correct framework template changed framework Cα pLDDT from
**59.1 to 96.2**, CDR Cα pLDDT from **46.9 to 81.2**, and framework Cα RMSD to
the experimental structure from **8.03 Å to 0.28 Å**. CDR coordinates were never
supplied. This uses the same antibody's experimental framework and therefore
measures scaffold conditioning, not blind structure prediction. It is one
native folding control, not evidence that every design will improve.

Two complete AF3 design pilots used 1RI8 VHH/lysozyme and 5JYL scFv/P-cadherin:
one seed each, 100% CDR masking, eight cycles and two ABMPNN samples per cycle.
Both completed all 16 candidate assessments. Retained inputs passed checks for
empty antibody MSAs, unchanged framework identities, absent CDR mappings and a
constant masked template. The scFv template additionally excluded the linker.
Neither campaign produced an accepted export. Their best design-model ipTM values
were **0.156** and **0.678**, respectively; these are template-conditioned scores.

[Recorded results and provenance](framework-template-20261130.json) retain the
per-model control measurements and pilot results. The broader
[eleven-designer MSA experiment](all-designer-framework-msa.md) used no structural
templates; its conclusions do not compare this newly added protocol.

## Assessing designs

A framework template can stabilize the known scaffold while leaving CDR shape
and docking difficult. Template-conditioned confidence measures consistency with
that supplied prior. It does not demonstrate that an antibody folds correctly
without the template, or that it binds its antigen.

When comparing design strategies, use the same framework template and target
evidence for all validation arms, and retain separate untemplated assessments if
testing unconstrained refolding. Passing ipTM or ipSAE thresholds alone does not
establish binding.

## Reproduce the geometry check

Prepare the public antibody panel using `tools.prepare_antibody_msa` as described
in the [MSA study](antibody-msa.md), and obtain its recorded 1RI8 structure.
With native checkpoints available, choose an unoccupied physical GPU:

```sh
python -m tools.audit_framework_templates \
  --fixtures runs/panel/design-fixtures.json \
  --structure runs/panel/structures/1RI8.cif --chain A \
  --gpu 0 --output runs/framework-template-controls
```

The default audit checks all eleven model IDs, with explicit unsupported entries
for the two ESMFold2 variants. No antibody MSA or CDR coordinates are supplied.
