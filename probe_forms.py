"""
probe_forms.py — Phase 2 Step 0: validate the three candidate functional-form
ORCA %method decks on the lab pod BEFORE building the abstraction or wiring the
agent. For each form we run H2O at two parameter sets and assert (a) ORCA runs
and (b) the energy RESPONDS to the parameters (esp. omega for the RSH form).

This is a de-risking probe, not part of the optimization loop. Run it once;
when all three forms pass, the verified blocks get promoted into functionals.py.

    python probe_forms.py

Needs only Pageant (key qclab_zhang) + plink + a running zhang-orca pod. The
Ollama tunnel is NOT required (ORCA goes via plink -> kubectl exec directly).
"""
import asyncio
import logging
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
except (AttributeError, ValueError):
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("probe")

from orca_runner import run_orca

# H2O at the SAE6 geometry (benchmark.py).
H2O_XYZ = (
    "O   0.000   0.000   0.000\n"
    "H   0.757   0.586   0.000\n"
    "H  -0.757   0.586   0.000"
)
KEYWORD_LINE = "TightSCF"   # BASIS is appended by orca_runner._build_input

# Minimum |dE| (Eh) between two parameter sets to call a form "responsive".
RESPONSE_TOL = 1e-4


# --- Functional-form %method renderers (ORCA 6.1 manual) -------------------

def render_gh(p: dict) -> str:
    """Global hybrid: Becke88 exchange + LYP correlation (B3LYP-family)."""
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


def render_rsh(p: dict) -> str:
    """Range-separated hybrid: long-range-corrected PBE exchange + LYP,
    with tunable range-separation parameter omega (RangeSepMu)."""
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


def render_mgga(p: dict) -> str:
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


# Two parameter sets per form; the second perturbs the form's signature knob.
PROBES = {
    "GH": {
        "render": render_gh,
        "p1": {"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81},
        "p2": {"ACM_A": 0.35, "ACM_B": 0.60, "ACM_C": 0.90},  # vary HF/GGA mix
    },
    "RSH": {
        "render": render_rsh,
        "p1": {"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81, "omega": 0.20},
        "p2": {"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81, "omega": 0.50},  # vary omega only
    },
    "mGGA": {
        "render": render_mgga,
        "p1": {"ACM_A": 0.10, "ACM_B": 0.90, "ACM_C": 1.00},
        "p2": {"ACM_A": 0.25, "ACM_B": 0.75, "ACM_C": 1.00},  # vary HF mix
    },
}


async def _run(form: str, tag: str, render, params: dict) -> float | None:
    block = render(params)
    log.info(f"[{form}/{tag}] %method:\n{block}")
    try:
        props = await run_orca(
            label=f"probe_{form}_{tag}",
            keyword_line=KEYWORD_LINE,
            charge=0, mult=1, xyz=H2O_XYZ,
            acm={}, unrestricted=False,
            method_block=block,
        )
        return props["energy_eh"]
    except Exception as exc:
        log.error(f"[{form}/{tag}] FAILED: {exc}")
        return None


async def main() -> int:
    log.info("Phase 2 Step 0: probing functional-form decks on H2O\n")
    results = {}
    for form, spec in PROBES.items():
        e1 = await _run(form, "p1", spec["render"], spec["p1"])
        e2 = await _run(form, "p2", spec["render"], spec["p2"])
        if e1 is None or e2 is None:
            results[form] = ("RUN_FAILED", e1, e2)
            continue
        de = abs(e1 - e2)
        ok = de >= RESPONSE_TOL
        results[form] = ("OK" if ok else "UNRESPONSIVE", e1, e2)
        log.info(
            f"[{form}] E(p1)={e1:.8f}  E(p2)={e2:.8f}  |dE|={de:.6f} Eh  "
            f"-> {'RESPONSIVE' if ok else 'NO RESPONSE (params ignored?)'}\n"
        )

    log.info("=" * 60)
    log.info("  Probe summary")
    all_ok = True
    for form, (status, e1, e2) in results.items():
        log.info(f"  {form:5s}: {status}")
        all_ok = all_ok and status == "OK"
    log.info("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
