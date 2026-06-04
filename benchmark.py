"""
Small atomization energy benchmark (SAE6).

Six small closed-shell molecules covering C, H, N, O chemistry.
Reference values: experimental 0 K atomization energies (kcal/mol)
from NIST/JANAF, consistent with isolated-atom ground states.

Geometries: experimental equilibrium structures (NIST CCCBDB).
"""

HARTREE_TO_KCAL = 627.5094740631

# --- Atomic reference states ------------------------------------------------
# (charge, spin multiplicity) for ground-state atoms
ATOMS = {
    "H": (0, 2),   # 1s¹  → doublet
    "C": (0, 3),   # 2s²2p² → triplet
    "N": (0, 4),   # 2s²2p³ → quartet
    "O": (0, 3),   # 2s²2p⁴ → triplet
}

# --- Benchmark molecules ----------------------------------------------------
MOLECULES = [
    {
        "name": "H2",
        "charge": 0, "mult": 1,
        "xyz": (
            "H   0.000   0.000   0.000\n"
            "H   0.000   0.000   0.741"
        ),
        "atoms": {"H": 2},
        "ref_ae": 109.5,   # kcal/mol
    },
    {
        "name": "N2",
        "charge": 0, "mult": 1,
        "xyz": (
            "N   0.000   0.000   0.000\n"
            "N   0.000   0.000   1.098"
        ),
        "atoms": {"N": 2},
        "ref_ae": 228.4,
    },
    {
        "name": "CO",
        "charge": 0, "mult": 1,
        "xyz": (
            "C   0.000   0.000   0.000\n"
            "O   0.000   0.000   1.128"
        ),
        "atoms": {"C": 1, "O": 1},
        "ref_ae": 259.3,
    },
    {
        "name": "H2O",
        "charge": 0, "mult": 1,
        # O-H = 0.957 Å, H-O-H = 104.52°
        "xyz": (
            "O   0.000   0.000   0.000\n"
            "H   0.757   0.586   0.000\n"
            "H  -0.757   0.586   0.000"
        ),
        "atoms": {"H": 2, "O": 1},
        "ref_ae": 221.6,
    },
    {
        "name": "CH4",
        "charge": 0, "mult": 1,
        # C-H = 1.087 Å, Td symmetry — H at (±a, ±a, ±a) with even # of +
        "xyz": (
            "C   0.000   0.000   0.000\n"
            "H   0.628   0.628   0.628\n"
            "H  -0.628  -0.628   0.628\n"
            "H  -0.628   0.628  -0.628\n"
            "H   0.628  -0.628  -0.628"
        ),
        "atoms": {"C": 1, "H": 4},
        "ref_ae": 420.4,
    },
    {
        "name": "NH3",
        "charge": 0, "mult": 1,
        # N-H = 1.012 Å, H-N-H = 106.67°, C3v symmetry
        "xyz": (
            "N   0.000   0.000   0.000\n"
            "H   0.937   0.000   0.382\n"
            "H  -0.469   0.811   0.382\n"
            "H  -0.469  -0.811   0.382"
        ),
        "atoms": {"N": 1, "H": 3},
        "ref_ae": 297.0,
    },
]
