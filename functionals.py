"""
functionals.py — Phase 2 functional-form abstraction (the agent's categorical
action space). Each FunctionalForm knows its tunable parameter names, how to
project a raw parameter vector into the feasible region, and how to render its
ORCA %method block. All three %method templates were verified against the ORCA
6.1 manual and validated live on the pod (probe_forms.py, 2026-06-02) — they run
and are parameter-responsive. See memory orca-acm-phase2-orca-decks.

The functional is defined ENTIRELY in the %method block; the ORCA keyword line
carries only run/SCF/basis (e.g. "! TightSCF def2-TZVP"), no functional name.

ACM model (ORCA manual 3.4.4, eq 3.5):
    E_XC = a·E_X^HF + (1−a)·E_X^LSD + b·E_X^GGA + E_C^LSD + c·E_C^GGA
with a=ScalHFX=ACM_A, b=ScalDFX=ACM_B, c=ScalGGAC=ACM_C. NOTE: the Slater (LSD)
exchange coefficient is (1−a), tied to A ALONE; b independently scales the
exchange GRADIENT CORRECTION. There is NO A+B=1 or A+B≤1 requirement in ORCA —
ACM_A and ACM_B are independent free parameters (B3LYP itself uses 0.20/0.72).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from utils import project_acm

# Keyword line shared by all forms (BASIS is appended by orca_runner._build_input).
KEYWORD_LINE = "TightSCF"


# --- %method renderers (validated on the pod) -------------------------------

def _render_gh(p: dict) -> str:
    """Global hybrid: Becke88 exchange + LYP correlation (B3LYP family)."""
    return (
        "%method\n"
        "  Method      DFT\n"
        "  Exchange    X_BECKE\n"
        "  Correlation C_LYP\n"
        "  LDAOpt      C_VWN5\n"
        f"  ScalHFX     {p['ACM_A']:.6f}\n"
        f"  ScalDFX     {p['ACM_B']:.6f}\n"
        f"  ScalGGAC    {p['ACM_C']:.6f}\n"
        f"  ScalLDAC    {p['ACM_C']:.6f}\n"
        "end"
    )


def _render_rsh(p: dict) -> str:
    """Range-separated hybrid: long-range-corrected PBE exchange + LYP, with a
    tunable range-separation parameter omega (RangeSepMu, bohr^-1)."""
    return (
        "%method\n"
        "  Method       DFT\n"
        "  Exchange     X_LRCPBE\n"
        "  Correlation  C_LYP\n"
        "  LDAOpt       C_PWLDA\n"
        f"  ScalHFX      {p['ACM_A']:.6f}\n"
        f"  ScalDFX      {p['ACM_B']:.6f}\n"
        f"  ScalGGAC     {p['ACM_C']:.6f}\n"
        f"  ScalLDAC     {p['ACM_C']:.6f}\n"
        "  RangeSepEXX  true\n"
        f"  RangeSepMu   {p['omega']:.6f}\n"
        "  RangeSepScal 1.00\n"
        "end"
    )


def _render_mgga(p: dict) -> str:
    """Meta-GGA hybrid: TPSS exchange + TPSS correlation with tunable HF mix."""
    return (
        "%method\n"
        "  Method      DFT\n"
        "  Exchange    X_TPSS\n"
        "  Correlation C_TPSS\n"
        "  LDAOpt      C_PWLDA\n"
        f"  ScalHFX     {p['ACM_A']:.6f}\n"
        f"  ScalDFX     {p['ACM_B']:.6f}\n"
        f"  ScalGGAC    {p['ACM_C']:.6f}\n"
        f"  ScalLDAC    {p['ACM_C']:.6f}\n"
        "end"
    )


@dataclass(frozen=True)
class FunctionalForm:
    name: str
    param_names: tuple[str, ...]
    render: Callable[[dict], str]
    # B3LYP-like default starting point for this form's parameters.
    default_params: dict


# project_acm clamps ACM_A/B/C to [0,1] and (for a 4-vector) omega to [0.05,1.0].
# It ALSO rescales when ACM_A+ACM_B>1 — that is a project heuristic guard, NOT an
# ORCA requirement (manual 3.4.4 imposes no A+B constraint). Revisit if it ever
# distorts the search near high HF + high gradient-correction.
def project(form: "FunctionalForm", arr: np.ndarray) -> np.ndarray:
    return project_acm(arr)


FORMS: dict[str, FunctionalForm] = {
    "GH": FunctionalForm(
        name="GH",
        param_names=("ACM_A", "ACM_B", "ACM_C"),
        render=_render_gh,
        default_params={"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81},
    ),
    "RSH": FunctionalForm(
        name="RSH",
        param_names=("ACM_A", "ACM_B", "ACM_C", "omega"),
        render=_render_rsh,
        default_params={"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81, "omega": 0.30},
    ),
    "mGGA": FunctionalForm(
        name="mGGA",
        param_names=("ACM_A", "ACM_B", "ACM_C"),
        render=_render_mgga,
        default_params={"ACM_A": 0.10, "ACM_B": 0.90, "ACM_C": 1.00},
    ),
}

FORM_NAMES = tuple(FORMS.keys())
