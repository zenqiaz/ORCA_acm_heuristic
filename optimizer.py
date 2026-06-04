"""
optimizer.py — Nelder-Mead with agent-controllable reflection coefficient.

Each call to run_round() performs at most max_steps NM steps starting from
a provided simplex, returning an NMResult with the best parameters found,
the step trajectory, and total objective evaluations this round.

The caller (main.py hybrid loop) is responsible for:
  - Building the initial simplex via build_simplex()
  - Deciding γ each round from the agent's MetaDecision
  - Choosing project_fn to enforce parameter constraints

Objective function contract:
  evaluate_fn(params: dict) -> float   (lower is better; sync wrapper over ORCA)
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class NMResult:
    best_params: dict
    best_value: float
    simplex: np.ndarray
    history: list = field(default_factory=list)  # [(params_dict, mae), ...]
    n_evals: int = 0
    stagnated: bool = False


def build_simplex(
    center: dict,
    param_names: list[str],
    scale: float,
    project_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Build initial simplex of shape (n+1, n) around center with given scale."""
    c = np.array([center[k] for k in param_names], dtype=float)
    n = len(c)
    sim = np.empty((n + 1, n))
    sim[0] = project_fn(c)
    for i in range(n):
        v = c.copy()
        v[i] += scale
        sim[i + 1] = project_fn(v)
    return sim


def _arr_to_params(arr: np.ndarray, param_names: list[str]) -> dict:
    return {k: round(float(v), 4) for k, v in zip(param_names, arr)}


async def run_round(
    evaluate_fn: Callable[[dict], float],
    simplex: np.ndarray,
    param_names: list[str],
    project_fn: Callable[[np.ndarray], np.ndarray],
    gamma: float = 1.0,
    rho: float = 0.5,
    sigma: float = 0.5,
    chi: float = 2.0,
    max_steps: int = 20,
    fatol: float = 0.05,
) -> NMResult:
    """
    Run at most max_steps Nelder-Mead steps and return NMResult.

    Args:
        evaluate_fn: async callable dict → float (objective, lower = better)
        simplex:     initial simplex (n+1, n)
        param_names: ordered parameter names matching simplex columns
        project_fn:  maps any array to the nearest feasible point
        gamma:       reflection coefficient (agent-controlled)
        rho:         contraction coefficient
        sigma:       shrink coefficient
        chi:         expansion coefficient
        max_steps:   maximum NM iterations this round
        fatol:       function-value convergence tolerance
    """
    n = simplex.shape[1]
    sim = simplex.copy()
    history: list = []

    # Evaluate all n+1 initial vertices
    fvals = np.array([
        await evaluate_fn(_arr_to_params(sim[i], param_names))
        for i in range(n + 1)
    ])
    n_evals = n + 1
    log.info(f"  [nm] initial simplex evaluated: best={fvals.min():.3f} worst={fvals.max():.3f}")

    for step in range(max_steps):
        order = np.argsort(fvals)
        sim, fvals = sim[order], fvals[order]

        best_val, worst_val = fvals[0], fvals[-1]
        history.append((_arr_to_params(sim[0], param_names), best_val))

        if worst_val - best_val < fatol:
            log.info(f"  [nm] converged at step {step} (Δf={worst_val - best_val:.4f})")
            break

        centroid = sim[:-1].mean(axis=0)

        # Reflection
        xr = project_fn(centroid + gamma * (centroid - sim[-1]))
        fr = await evaluate_fn(_arr_to_params(xr, param_names))
        n_evals += 1

        if fr < fvals[0]:
            # Expansion
            xe = project_fn(centroid + chi * (xr - centroid))
            fe = await evaluate_fn(_arr_to_params(xe, param_names))
            n_evals += 1
            sim[-1], fvals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fvals[-2]:
            sim[-1], fvals[-1] = xr, fr
        else:
            # Contraction / shrink
            if fr < fvals[-1]:
                xc = project_fn(centroid + rho * (xr - centroid))
                fc = await evaluate_fn(_arr_to_params(xc, param_names))
                n_evals += 1
                if fc <= fr:
                    sim[-1], fvals[-1] = xc, fc
                    continue
            else:
                xc = project_fn(centroid - rho * (centroid - sim[-1]))
                fc = await evaluate_fn(_arr_to_params(xc, param_names))
                n_evals += 1
                if fc < fvals[-1]:
                    sim[-1], fvals[-1] = xc, fc
                    continue

            # Shrink toward best
            for i in range(1, n + 1):
                sim[i] = project_fn(sim[0] + sigma * (sim[i] - sim[0]))
                fvals[i] = await evaluate_fn(_arr_to_params(sim[i], param_names))
            n_evals += n

        log.info(
            f"  [nm] step {step + 1:2d}  best={fvals.min():.3f}  "
            f"γ={gamma}  evals={n_evals}"
        )

    # Final sort
    order = np.argsort(fvals)
    sim, fvals = sim[order], fvals[order]

    initial_best = history[0][1] if history else fvals[0]
    stagnated = bool(abs(fvals[0] - initial_best) < fatol)

    return NMResult(
        best_params=_arr_to_params(sim[0], param_names),
        best_value=float(fvals[0]),
        simplex=sim,
        history=history,
        n_evals=n_evals,
        stagnated=stagnated,
    )
