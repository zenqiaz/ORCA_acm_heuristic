"""
Smoke test — run this before main.py to verify all components work.

Checks (in order, short-circuits on pod-connectivity failure):
  1. Pod connectivity: zhang-orca Running (plink -> kubectl)
  2. ORCA binary present in the pod
  3. Direct-exec round-trip: H2O single point via orca_runner.run_orca
  4. Agent API call returns a valid JSON proposal (local Ollama)

Usage:
    python test_smoke.py
Exit code 0 = all pass, 1 = one or more failures.
"""

import asyncio
import logging
import subprocess
import sys
from pathlib import Path

# Config import loads .env / .env.lab automatically
from config import (
    PLINK, LAB_SSH_HOST, ORCA_POD, ORCA_NS, ORCA_BIN,
    LLM_MODEL, INIT_PARAMS,
)
from orca_runner import run_orca
from agent import propose

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            Path(__file__).parent / "smoke_test.log", mode="w", encoding="utf-8"
        ),
    ],
)
log = logging.getLogger("smoke")

PASS = "PASS"
FAIL = "FAIL"


def _sep(title: str = "") -> None:
    log.info("-" * 56)
    if title:
        log.info(f"  {title}")
        log.info("-" * 56)


def _plink(remote_cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    args = [PLINK, "-ssh", "-batch", "-agent", LAB_SSH_HOST, remote_cmd]
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_pod() -> bool:
    _sep("1 · Pod connectivity")
    log.info(f"  Host : {LAB_SSH_HOST}")
    log.info(f"  Pod  : {ORCA_POD} (ns {ORCA_NS})")
    try:
        r = _plink(
            f"kubectl get pod {ORCA_POD} -n {ORCA_NS} "
            f"-o jsonpath={{.status.phase}}"
        )
        phase = r.stdout.strip()
        if phase == "Running":
            log.info(f"  [{PASS}]  Pod is Running")
            return True
        log.error(f"  [{FAIL}]  Pod phase = {phase!r} (rc={r.returncode})")
        if r.stderr:
            log.error(f"  stderr: {r.stderr.strip()[:300]}")
        return False
    except Exception as exc:
        log.error(f"  [{FAIL}]  {exc}")
        return False


def check_orca_binary() -> bool:
    _sep("2 · ORCA binary in pod")
    log.info(f"  Path : {ORCA_BIN}")
    try:
        # `-- test -x <path>` has no spaces/quotes to mangle; use the exit code.
        r = _plink(f"kubectl exec {ORCA_POD} -n {ORCA_NS} -- test -x {ORCA_BIN}")
        if r.returncode == 0:
            log.info(f"  [{PASS}]  Binary present and executable")
            return True
        log.error(f"  [{FAIL}]  Not found (rc={r.returncode}): {r.stderr.strip()[:200]}")
        return False
    except Exception as exc:
        log.error(f"  [{FAIL}]  {exc}")
        return False


def check_orca_run() -> bool:
    _sep("3 · Direct-exec round-trip  (H2O single point)")
    xyz = "O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0"
    try:
        log.info("  Running H2O SP in pod (expect a few seconds) ...")
        props = asyncio.run(
            run_orca(
                label="smoke_h2o",
                keyword_line="B3LYP",
                charge=0,
                mult=1,
                xyz=xyz,
                acm=INIT_PARAMS,
                unrestricted=False,
            )
        )
    except Exception as exc:
        log.error(f"  [{FAIL}]  {exc}")
        return False

    energy = props.get("energy_eh")
    if energy is None:
        log.error(f"  [{FAIL}]  No energy in result: {props}")
        return False
    log.info(f"  [{PASS}]  Energy = {energy:.8f} Eh")
    if (gap := props.get("homo_lumo_gap_ev")) is not None:
        log.info(f"           HOMO-LUMO gap = {gap:.3f} eV")
    if (dip := props.get("dipole_moment_debye")) is not None:
        log.info(f"           Dipole moment = {dip:.3f} D")
    return True


def check_agent_api() -> bool:
    _sep("4 · Agent API (local Ollama)")
    log.info(f"  Model: {LLM_MODEL}")
    fake_results = {
        "H2":  {"calc": 112.3, "ref": 109.5, "error": +2.8, "homo_lumo_gap_ev": 11.2},
        "N2":  {"calc": 221.1, "ref": 228.4, "error": -7.3, "homo_lumo_gap_ev": 9.8},
        "CO":  {"calc": 255.8, "ref": 259.3, "error": -3.5, "dipole_moment_debye": 0.21},
        "H2O": {"calc": 224.1, "ref": 221.6, "error": +2.5, "dipole_moment_debye": 1.98},
        "CH4": {"calc": 418.2, "ref": 420.4, "error": -2.2},
        "NH3": {"calc": 299.8, "ref": 297.0, "error": +2.8, "dipole_moment_debye": 1.62},
        "MAE": 3.52,
    }
    log.info("  Sending mock benchmark result ...")
    try:
        proposal, usage = propose(INIT_PARAMS, fake_results, [])
        required = {"diagnosis", "ACM_A", "ACM_B", "ACM_C"}
        missing = required - proposal.keys()
        if missing:
            log.error(f"  [{FAIL}]  Response missing keys: {missing}")
            return False
        a, b, c = proposal["ACM_A"], proposal["ACM_B"], proposal["ACM_C"]
        if a + b > 1.0 + 1e-6:
            log.error(f"  [{FAIL}]  Constraint violated: ACM_A + ACM_B = {a+b:.4f}")
            return False
        log.info(f"  [{PASS}]  Valid JSON proposal received")
        log.info(f"  ACM_A={a}  ACM_B={b}  ACM_C={c}")
        log.info(f"  Tokens  prompt={usage['prompt']}  completion={usage['completion']}  total={usage['total']}")
        return True
    except Exception as exc:
        log.error(f"  [{FAIL}]  {exc}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    _sep()
    log.info("  ACM Workflow — Smoke Test (lab pod / direct-exec)")
    log.info(f"  Log file: {Path(__file__).parent / 'smoke_test.log'}")
    _sep()

    results: dict[str, bool] = {}
    results["pod"] = check_pod()
    if not results["pod"]:
        log.error("  Pod unreachable — skipping ORCA tests")
        results["orca_binary"] = False
        results["orca_run"] = False
    else:
        results["orca_binary"] = check_orca_binary()
        results["orca_run"] = check_orca_run() if results["orca_binary"] else False
        if not results["orca_binary"]:
            log.warning("  ORCA binary missing — skipping SP run")

    results["agent"] = check_agent_api()

    _sep("Summary")
    labels = {
        "pod":         "Pod connectivity",
        "orca_binary": "ORCA binary in pod",
        "orca_run":    "ORCA H2O single point",
        "agent":       "Agent API (Ollama)",
    }
    all_pass = all(results[k] for k in labels)
    for key, label in labels.items():
        log.info(f"  [{PASS if results[key] else FAIL}]  {label}")

    _sep()
    if all_pass:
        log.info("  All checks passed — ready to run main.py")
    else:
        log.error("  One or more checks failed — fix before running main.py")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
