"""
g2rc_evaluator.py — evaluate a (functional form, params) pair against the G2RC
reaction-energy subset of GMTKN55 (Phase 2 objective).

For a chosen FunctionalForm + parameter dict we render one %method block, run a
single-point energy for each of the 47 neutral closed-shell species concurrently
in the pod, then combine them per reaction stoichiometry and return the MAE of
the 25 reaction energies vs the W2-F12 reference. Mirrors evaluator.py (SAE6) but
the objective is reaction energies, not atomization energies.
"""
import asyncio
import logging
import uuid

from config import MAX_CONCURRENT_JOBS
from functionals import FunctionalForm, KEYWORD_LINE
from gmtkn55_g2rc import SPECIES, REACTIONS, mae_kcal, reaction_energies_kcal
from orca_runner import run_orca

log = logging.getLogger(__name__)


async def evaluate_g2rc(form: FunctionalForm, params: dict) -> dict:
    """
    Run all 47 G2RC species single points for (form, params) and return:
        {"MAE": float,
         "reactions": [{"systems","coeffs","ref","calc","error"}, ...],
         "species_energy_eh": {id: float}}
    All reaction energies in kcal/mol.
    """
    run_id = uuid.uuid4().hex[:8]
    method_block = form.render(params)

    jobs = [
        {
            "id": sid,
            "label": f"{run_id}_g2rc_{sid}",
            "kwargs": dict(
                label=f"{run_id}_g2rc_{sid}",
                keyword_line=KEYWORD_LINE,
                charge=sp["charge"],
                mult=sp["mult"],
                xyz=sp["xyz"],
                acm={},                       # unused; method_block is authoritative
                unrestricted=False,           # all G2RC species are closed-shell singlets
                method_block=method_block,
            ),
        }
        for sid, sp in SPECIES.items()
    ]

    log.info(
        f"  [g2rc] form={form.name}  {len(jobs)} species jobs in pod "
        f"(max {MAX_CONCURRENT_JOBS} concurrent)"
    )

    sem = asyncio.Semaphore(MAX_CONCURRENT_JOBS)

    async def _run_job(job: dict) -> tuple[int, float]:
        async with sem:
            props = await run_orca(**job["kwargs"])
        return job["id"], props["energy_eh"]

    energies = dict(await asyncio.gather(*[_run_job(j) for j in jobs]))

    de = reaction_energies_kcal(energies)
    reactions = [
        {
            "systems": r["systems"],
            "coeffs":  r["coeffs"],
            "ref":     r["ref_kcal"],
            "calc":    round(d, 2),
            "error":   round(d - r["ref_kcal"], 2),
        }
        for r, d in zip(REACTIONS, de)
    ]
    mae = round(mae_kcal(energies), 3)
    log.info(f"  [g2rc] form={form.name}  MAE = {mae} kcal/mol over {len(REACTIONS)} reactions")

    return {"MAE": mae, "reactions": reactions, "species_energy_eh": energies}
