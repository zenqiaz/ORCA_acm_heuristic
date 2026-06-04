"""
Evaluate a set of ACM parameters against the SAE6 benchmark.

All atom and molecule jobs are dispatched concurrently with asyncio.gather,
bounded by a semaphore (MAX_CONCURRENT_JOBS). Each job runs ORCA in the lab
pod via orca_runner.run_orca (plink -> kubectl exec); there is no MCP session.
"""

import asyncio
import logging
import uuid

from benchmark import MOLECULES, ATOMS, HARTREE_TO_KCAL
from config import MAX_CONCURRENT_JOBS
from orca_runner import run_orca

log = logging.getLogger(__name__)

FUNCTIONAL_KW = "B3LYP"


async def evaluate(acm: dict) -> dict:
    """
    Run all benchmark calculations for the given ACM parameters.

    Returns:
        {
          "H2":  {"calc": float, "ref": float, "error": float},
          ...
          "MAE": float,
        }
        All energies in kcal/mol.
    """
    run_id = uuid.uuid4().hex[:8]

    needed_atoms = sorted({elem for mol in MOLECULES for elem in mol["atoms"]})

    atom_jobs = [
        {
            "kind":  "atom",
            "elem":  elem,
            "label": f"{run_id}_{elem}_atom",
            "kwargs": dict(
                label=f"{run_id}_{elem}_atom",
                keyword_line=FUNCTIONAL_KW,
                charge=ATOMS[elem][0],
                mult=ATOMS[elem][1],
                xyz=f"{elem}   0.0   0.0   0.0",
                acm=acm,
                unrestricted=True,
            ),
        }
        for elem in needed_atoms
    ]

    mol_jobs = [
        {
            "kind":   "mol",
            "name":   mol["name"],
            "ref_ae": mol["ref_ae"],
            "atoms":  mol["atoms"],
            "label":  f"{run_id}_{mol['name']}_mol",
            "kwargs": dict(
                label=f"{run_id}_{mol['name']}_mol",
                keyword_line=FUNCTIONAL_KW,
                charge=mol["charge"],
                mult=mol["mult"],
                xyz=mol["xyz"],
                acm=acm,
                unrestricted=False,
            ),
        }
        for mol in MOLECULES
    ]

    all_jobs = atom_jobs + mol_jobs
    log.info(
        f"  [eval] {len(all_jobs)} jobs in pod "
        f"(max {MAX_CONCURRENT_JOBS} concurrent)"
    )

    sem = asyncio.Semaphore(MAX_CONCURRENT_JOBS)

    async def _run_job(job: dict) -> tuple[str, dict]:
        async with sem:
            props = await run_orca(**job["kwargs"])
        return job["label"], props

    results_list = await asyncio.gather(*[_run_job(j) for j in all_jobs])
    raw_results: dict[str, dict] = dict(results_list)

    # Collect atom energies
    atom_e = {j["elem"]: raw_results[j["label"]]["energy_eh"] for j in atom_jobs}

    # Compute atomization energies
    results: dict = {}
    abs_errors: list[float] = []

    for job in mol_jobs:
        mol_props = raw_results[job["label"]]
        mol_e = mol_props["energy_eh"]
        ae_hartree = (
            sum(atom_e[elem] * count for elem, count in job["atoms"].items())
            - mol_e
        )
        ae_calc = ae_hartree * HARTREE_TO_KCAL
        ae_ref  = job["ref_ae"]
        error   = ae_calc - ae_ref

        entry: dict = {
            "calc":  round(ae_calc, 2),
            "ref":   ae_ref,
            "error": round(error, 2),
        }
        for key in ("dipole_moment_debye", "homo_lumo_gap_ev", "mulliken_charges"):
            if key in mol_props:
                entry[key] = mol_props[key]

        results[job["name"]] = entry
        abs_errors.append(abs(error))

    results["MAE"] = round(sum(abs_errors) / len(abs_errors), 2)
    return results
