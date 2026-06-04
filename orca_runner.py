"""
orca_runner.py — run ORCA in the lab pod via `plink -> kubectl exec` (direct-exec).

No MCP / OPI. For each job we build an ORCA input, pipe a small bash script to
`kubectl exec -i <pod> -- bash -s` inside the zhang-orca pod, run ORCA serially in
a per-job scratch dir, capture the .out from stdout, and parse it locally
(energy via utils.extract_total_energy, plus dipole / HOMO-LUMO gap best-effort).

The pod has no internet egress and needs no Python — only the staged ORCA binary.
Connection from Windows uses plink + Pageant (key qclab_zhang) to qcl, then kubectl.
"""

import asyncio
import logging
import re
import time

from config import (
    PLINK, LAB_SSH_HOST, ORCA_POD, ORCA_NS,
    ORCA_DIR, ORCA_BIN, ORCA_SCRATCH, BASIS, ORCA_THREADS,
)
from utils import extract_total_energy

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input construction
# ---------------------------------------------------------------------------

def _build_input(
    keyword_line: str,
    charge: int,
    mult: int,
    xyz: str,
    acm: dict,
    unrestricted: bool,
    method_block: str | None = None,
) -> str:
    """Build a complete ORCA input deck.

    The %method block comes from `method_block` verbatim when provided (Phase 2
    functional-form selection renders its own block); otherwise the legacy ACM
    global-hybrid block is built from `acm`.
    """
    uks = "UKS " if unrestricted else ""
    acm_block = method_block if method_block is not None else (
        f"%method\n"
        f"  ACM {acm['ACM_A']:.6f}, {acm['ACM_B']:.6f}, {acm['ACM_C']:.6f}\n"
        f"end"
    )
    body = "\n".join(ln.strip() for ln in xyz.strip().splitlines() if ln.strip())
    return (
        f"! {uks}{keyword_line} {BASIS}\n"
        f"{acm_block}\n"
        f"* xyz {charge} {mult}\n"
        f"{body}\n"
        f"*\n"
    )


def _build_remote_script(label: str, inp: str) -> str:
    """Bash script piped to the pod: write input, run ORCA, always clean scratch."""
    workdir = f"{ORCA_SCRATCH}/{label}"
    return (
        f'W={workdir}\n'
        f'mkdir -p "$W" && cd "$W"\n'
        f"cat > job.inp <<'ORCA_INPUT_EOF'\n"
        f"{inp}"
        f"ORCA_INPUT_EOF\n"
        f"export PATH={ORCA_DIR}:$PATH\n"
        # Pin BLAS/OpenMP threads: the pod is CPU-capped at 8 cores but `nproc`
        # reports 36, so unpinned BLAS oversubscribes. Parallelism is across jobs.
        f"export OMP_NUM_THREADS={ORCA_THREADS}\n"
        f"export OPENBLAS_NUM_THREADS={ORCA_THREADS}\n"
        f"export MKL_NUM_THREADS={ORCA_THREADS}\n"
        f"export OMP_THREAD_LIMIT={ORCA_THREADS}\n"
        f"{ORCA_BIN} job.inp 2>&1\n"
        f"rc=$?\n"
        f'cd / && rm -rf "$W"\n'
        f"exit $rc\n"
    )


# ---------------------------------------------------------------------------
# Output parsing helpers (energy lives in utils.extract_total_energy)
# ---------------------------------------------------------------------------

_DIPOLE_RE = re.compile(r"Magnitude \(Debye\)\s*:?\s*([-\d.]+)")


def _parse_dipole_debye(output: str) -> float | None:
    matches = _DIPOLE_RE.findall(output)
    return float(matches[-1]) if matches else None


def _parse_homo_lumo_gap_ev(output: str) -> float | None:
    """Best-effort HOMO-LUMO gap from the ORBITAL ENERGIES table (in eV)."""
    try:
        lines = output.splitlines()
        start = next(
            i for i, ln in enumerate(lines) if "ORBITAL ENERGIES" in ln.upper()
        )
        homo_ev = None
        for ln in lines[start + 1:]:
            parts = ln.split()
            # rows look like:  NO   OCC      E(Eh)        E(eV)
            if len(parts) >= 4:
                try:
                    occ = float(parts[1])
                    e_ev = float(parts[3])
                except ValueError:
                    if homo_ev is not None:
                        break          # left the numeric table
                    continue
                if occ > 0.5:
                    homo_ev = e_ev
                else:
                    if homo_ev is not None:
                        return round(e_ev - homo_ev, 3)
        return None
    except (StopIteration, Exception):
        return None


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

async def run_orca(
    label: str,
    keyword_line: str,
    charge: int,
    mult: int,
    xyz: str,
    acm: dict,
    unrestricted: bool = False,
    method_block: str | None = None,
) -> dict:
    """
    Run one ORCA single point in the lab pod and return parsed properties.

    Returns at least {"energy_eh": float}; adds dipole_moment_debye and
    homo_lumo_gap_ev when parseable. Raises RuntimeError on ORCA failure.

    `method_block`, when given, is used as the %method block verbatim (Phase 2
    functional forms); otherwise the legacy ACM block is built from `acm`.
    """
    inp = _build_input(keyword_line, charge, mult, xyz, acm, unrestricted, method_block)
    script = _build_remote_script(label, inp)
    remote_cmd = f"kubectl exec -i {ORCA_POD} -n {ORCA_NS} -- bash -s"
    args = [PLINK, "-ssh", "-batch", "-agent", LAB_SSH_HOST, remote_cmd]

    t0 = time.perf_counter()
    log.info(f"  [orca] {label}  exec in pod {ORCA_POD}")

    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await proc.communicate(script.encode())
    output = out_b.decode(errors="replace")
    elapsed = time.perf_counter() - t0

    energy = extract_total_energy(output)
    if energy is None:
        tail = "\n".join(output.splitlines()[-15:])
        stderr = err_b.decode(errors="replace").strip()
        raise RuntimeError(
            f"ORCA failed for '{label}' (rc={proc.returncode}). "
            f"stderr: {stderr[:300]}\n--- output tail ---\n{tail}"
        )

    props: dict = {"energy_eh": float(energy)}
    if (dip := _parse_dipole_debye(output)) is not None:
        props["dipole_moment_debye"] = dip
    if (gap := _parse_homo_lumo_gap_ev(output)) is not None:
        props["homo_lumo_gap_ev"] = gap

    log.info(
        f"  [orca] {label}  E = {energy:.8f} Eh"
        + (f"  gap = {props['homo_lumo_gap_ev']:.2f} eV" if "homo_lumo_gap_ev" in props else "")
        + f"  ({elapsed:.1f}s)"
    )
    return props
