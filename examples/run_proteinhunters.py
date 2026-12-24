#!/usr/bin/env python
"""ProteinHunters-CUDA — one runnable example per modality.

    python examples/run_proteinhunters.py                    # list the examples
    python examples/run_proteinhunters.py protein_binder     # run one
    python examples/run_proteinhunters.py --gpu 2 cyclic     # pick the card
    python examples/run_proteinhunters.py --dry-run cyclic   # print, run nothing

Every example below is a complete command. Nothing points at a binary, a
weights directory or the MPNN environment: those resolve from the repo
layout, and `--binary` / `--weights-root` / `--mpnn-python` /
`--mpnn-entrypoint` / `--featurizer` / `--gradient-binary` are still there
when a path sits somewhere else.

Running one needs the compiled native source and model weights. `--dry-run`
does not: it prints the exact command and stops, which is the useful mode
without a GPU or before building the bundled native source. See README.md.

The settings here are sized to finish quickly, not to produce a binder worth
ordering. A real campaign runs more designs and more cycles.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs"

# ── targets ───────────────────────────────────────────────────────────────────
PDL1 = (
    "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
    "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
)
IL17RA = (
    "LRLLDHRALVCSQPGLNCTVKNSTCLDDSWIHPRNLTPSSPKDLQIQLHFAHTQQGDLFPVAHIEWTLQT"
    "DASILYLEGAELSVLQLNTNERLCVRFEFLSKLRHHHRRWRFTFSHFVVDPDQEYEVTVHHLPKPIPDGD"
)
EXISTING_BINDER = "GPDRERARELARILLKVIKLSDSPEARRQLLRNLEELAEKYKDPEVRRILEEAERYIK"
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
# IMGT CDR1/2/3 of the VHH above, as ANARCI numbers it: GRTFSYNP, ISRTGGST,
# AAAGVRAEDGRVRTLPSEYTF. Hard-coded so this runs without ANARCI installed;
# tests/test_antibody_schemes.py checks it still equals what ANARCI detects.
CDR_POSITIONS = "27-34,52-59,98-118"
DNA = "ATGCATGCATGCATGCATGC"
RNA = "AUGCAUGCAUGCAUGCAUGC"

SHORT = "--designs 1 --cycles 4 --mpnn-samples 2"

EXAMPLES = {
    # The reference is a predicted illustrative scaffold, not a validated binder.
    "motif_scaffold": f"""
        proteinhunters-generate --model boltz2 --workflow hallucination {SHORT}
          --target-seq {PDL1} --binder-length 32
          --motif-structure {ROOT}/examples/design/motif-reference.cif
          --motif-residues 5-7,18-20 --contact A:14,B:40@8 --pocket B:40,95@8
          --output {OUT}/motif_scaffold
    """,
    "dual_target": f"""
        proteinhunters-generate --model openbind0 --workflow hallucination {SHORT}
          --target-seq {PDL1} --target-seq {IL17RA} --binder-length 32
          --target-objective dual --msa-mode auto
          --output {OUT}/dual_target
    """,
    "bispecific": f"""
        proteinhunters-generate --model chai1 --workflow hallucination {SHORT}
          --target-seq {PDL1} --target-seq {IL17RA} --binder-length 32
          --target-objective bispecific --pocket B:40@8 --pocket C:10@8
          --msa-mode auto --output {OUT}/bispecific
    """,
    # 1. De-novo protein binder against a protein target.
    "protein_binder": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --target-seq {PDL1} --binder-length 80
          --output {OUT}/protein_binder
    """,
    # 2. Multimer target: one binder against a PD-L1 / IL-17RA heterodimer.
    #    Colon-separate the chains, or repeat --target-seq.
    "multimer_target": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --target-seq {PDL1}:{IL17RA} --binder-length 80
          --output {OUT}/multimer_target
    """,
    # 3. Small-molecule target by CCD code (SAM). --ligand-smiles takes SMILES
    #    instead, and both are repeatable.
    "small_molecule": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --ligand-ccd SAM --binder-length 60
          --output {OUT}/small_molecule
    """,
    # 4. DNA target. ESMFold2 reads protein chains only and refuses a nucleic
    #    target rather than dropping it, so this needs an all-atom model.
    "dna_target": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --nucleic-seq {DNA} --nucleic-type dna --binder-length 60
          --output {OUT}/dna_target
    """,
    # 5. RNA target.
    "rna_target": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --nucleic-seq {RNA} --nucleic-type rna --binder-length 60
          --output {OUT}/rna_target
    """,
    # 6. Cyclic peptide binder. --cyclic wraps the binder's relative positional
    #    encoding, so residue 1 sits one step from residue L. Offered for the
    #    four cyclic-qualified open models; the CLI names them if the
    #    chosen model is not one of them.
    "cyclic": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --target-seq {PDL1} --binder-length 20 --cyclic
          --output {OUT}/cyclic
    """,
    # 7. Antibody CDR redesign. The framework is held and the CDRs are
    #    redesigned. VHH and scFv are both accepted.
    #
    #    The ranges are spelled out so this runs anywhere. With ANARCI
    #    installed, drop --cdr-positions and it numbers the chain and finds
    #    them itself (IMGT by default, --cdr-definition to change it); without
    #    ANARCI the CLI asks for the ranges rather than guessing. These three
    #    are the IMGT loops of the VHH above, 1-based and inclusive.
    "antibody_cdr": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --target-seq {PDL1} --binder-seq {VHH} --binder-type antibody
          --cdr-positions {CDR_POSITIONS}
          --framework-template {ROOT}/examples/design/vhh-framework.cif
          --framework-template-chain A
          --output {OUT}/antibody_cdr
    """,
    # 8. Refine a binder you already have — from RFdiffusion, from an earlier
    #    campaign, from anywhere. --binder-seq starts the cycle from that
    #    sequence instead of a masked chain of --binder-length.
    "refine_binder": f"""
        proteinhunters-generate --model boltz2 --workflow cycling {SHORT}
          --target-seq {PDL1} --binder-seq {EXISTING_BINDER}
          --output {OUT}/refine_binder
    """,
    # 9. Gradient design search (BoltzDesign-style) rather than X-masking.
    "hallucination": f"""
        proteinhunters-generate --model boltz2 --workflow hallucination
          --designs 1 --cycles 1 --mpnn-samples 2 --hallucination-steps 125
          --target-seq {PDL1} --binder-length 80
          --output {OUT}/hallucination
    """,
    # 10. Soft-sequence initialization instead of X-masking.
    "gumbel": f"""
        proteinhunters-generate --model boltz2 --workflow gumbel {SHORT}
          --target-seq {PDL1} --binder-length 80
          --output {OUT}/gumbel
    """,
    # 11. Re-score a design with the default OpenDDE validator. This points at the
    #     design that ships with the repository so it runs on a clean checkout;
    #     pass any `exports/design-000` from a run of your own instead.
    #
    #     A short run often exports nothing. Acceptance needs ipTM past the
    #     gate, and four cycles on an 80-mer usually does not get there - the
    #     run completes, `summary.json` records `accepted: 0`, and `exports/`
    #     is absent. That is the gate working, not a failure.
    "predict": f"""
        proteinhunters-predict
          --design {ROOT}/examples/design
          --output {OUT}/predict
    """,
}

# One line per example, shown by the listing, so a user can pick a design type
# without reading each command. tests/test_examples.py keeps this in step with EXAMPLES.
DESCRIPTIONS = {
    "motif_scaffold": "Binder that keeps a fixed structural motif, with contact and pocket constraints (hallucination)",
    "dual_target": "One binder optimized against two separate antigens (hallucination)",
    "bispecific": "One binder optimized against two antigens and their joint complex (hallucination)",
    "protein_binder": "De novo binder to a protein target (cycling)",
    "multimer_target": "De novo binder to a multi-chain protein target (cycling)",
    "small_molecule": "De novo binder to a small molecule given by CCD code (cycling)",
    "dna_target": "De novo binder to a DNA target (cycling)",
    "rna_target": "De novo binder to an RNA target (cycling)",
    "cyclic": "Cyclic peptide binder to a protein target (cycling)",
    "antibody_cdr": "Antibody or VHH CDR redesign on a held framework (cycling)",
    "refine_binder": "Improve a binder sequence you already have (cycling)",
    "hallucination": "De novo binder by gradient search through the structure model (hallucination)",
    "gumbel": "De novo binder, cycling started from a Gumbel-softmax profile (gumbel)",
    "predict": "Re-score an existing design with the default OpenDDE validator",
}
GROUPS = (
    (
        "De novo binder targets",
        (
            "protein_binder",
            "multimer_target",
            "small_molecule",
            "dna_target",
            "rna_target",
        ),
    ),
    (
        "Constrained and multi-target design",
        ("motif_scaffold", "dual_target", "bispecific"),
    ),
    (
        "Antibody, cyclic and refinement",
        ("antibody_cdr", "cyclic", "refine_binder"),
    ),
    (
        "Design methods and validation",
        ("hallucination", "gumbel", "predict"),
    ),
)
# DNA and RNA *binders* (rather than targets) are designed by NAMPNN, which
# ships separately; add --binder-type dna|rna and --nampnn-entrypoint
# <path>/inference/run.py to any of the examples above.


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("example", nargs="?", help="which example to run")
    parser.add_argument("--gpu", default="0", help="GPU index (default 0)")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the command, run nothing"
    )
    args = parser.parse_args()

    if not args.example:
        print(__doc__)
        print("Examples:")
        width = max(map(len, EXAMPLES))
        for heading, names in GROUPS:
            print(f"\n  {heading}:")
            for name in names:
                print(f"    {name:<{width}}  {DESCRIPTIONS[name]}")
        return 0

    if args.example not in EXAMPLES:
        parser.error(
            f"unknown example {args.example!r}; choose from " + ", ".join(EXAMPLES)
        )

    command = shlex.split(EXAMPLES[args.example])
    if command[0] == "proteinhunters-generate":
        command += ["--gpu", args.gpu]

    print("$ " + " ".join(shlex.quote(part) for part in command) + "\n")
    if args.dry_run:
        return 0
    # the example's exit code is the runner's; a failure is reported,
    # not raised, so the caller sees what the command actually did
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
