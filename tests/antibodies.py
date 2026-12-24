"""Antibody sequences the CDR tests share, and the one ANARCI availability gate.

Each sequence is here because something outside this project says what its loops
are, so a disagreement points at our table rather than at a value we recorded
from our own output.

The gate lives here too. ANARCI being importable is not enough - it shells out
to HMMER's `hmmscan` - so the only honest check is to run a detection once and
see whether it returns. Doing that in each test module ran ANARCI once per
module at collection; doing it here runs it once.
"""

import pytest

from proteinhunters.antibody import anarci_available, detect_cdr_positions

# The VHH shipped in examples/run_proteinhunters.py.
VHH = (
    "MEVQLVESGGGLVQPGGSLRLSCAASGRTFSYNPMGWFRQAPGKGRELVAAISRTGGSTYYPDSVEGRFTI"
    "SRDNAKRMVYLQMNSLRAEDTAVYYCAAAGVRAEDGRVRTLPSEYTFWGQGTQVTVSSLEHHHHHH"
)
# Framework 4 of that VHH. A definition read against the wrong table lands here.
FRAMEWORK_4 = "WGQGTQVTVSS"

# Trastuzumab, whose CDRs are published, so these are ground truth from outside
# this project.
TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTIS"
    "ADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDF"
    "TLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
LINKER = "GGGGSGGGGSGGGGS"
TRASTUZUMAB_SCFV = TRASTUZUMAB_VH + LINKER + TRASTUZUMAB_VL

TRASTUZUMAB_KABAT = [
    "DTYIH",
    "RIYPTNGYTRYADSVKG",
    "WGGDGFYAMDY",
    "RASQDVNTAVA",
    "SASFLYS",
    "QQHYTTPPT",
]

# Germinal's nanobody scaffold, pdbs/nb.pdb, which its configs/run/vhh.yaml is
# written against.
GERMINAL_NB = (
    "QVQLVESGGGLVQPGGSLRLSCAASGGSEYSYSTFSLGWFRQAPGQGLEAVAAIASMGGLTYYADSVKGRFT"
    "ISRDNSKNTLYLQMNSLRAEDTAVYYCAAVRGYFMRLPSSHNFRYWGQGTLVTVSSRGR"
)
GERMINAL_NB_CDRS = "26-36,54-61,100-117"

# Germinal's scFv scaffold, pdbs/scfv.pdb, which is trastuzumab.
GERMINAL_SCFV = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISA"
    "DTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSAGGGGSGGGGSGGGSDIQMTQSPS"
    "SLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPE"
    "DFATYYCQQHYTTPPTFGQGTKVEIK"
)
GERMINAL_SCFV_DECLARED = ["26-33", "51-58", "97-109", "162-167", "185-190", "224-232"]


def _usable():
    if not anarci_available():
        return False, "ANARCI is not installed"
    detected, why = detect_cdr_positions(VHH, scheme="imgt")
    if not detected:
        return False, f"ANARCI is installed but not usable: {why}"
    return True, ""


ANARCI_USABLE, ANARCI_REASON = _usable()
needs_anarci = pytest.mark.skipif(not ANARCI_USABLE, reason=ANARCI_REASON)
