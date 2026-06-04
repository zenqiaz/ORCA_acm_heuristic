"""
main.py — ACM parameter optimization: hybrid agent-NM loop and pure-agent loop.

Usage:
    python main.py                         # hybrid mode (default)
    python main.py --mode pure             # pure-agent OPRO loop (ablation)
    python main.py --mode hybrid --rounds 6
    python main.py --start ACM_A=0.25,ACM_B=0.70,ACM_C=0.85

Modes:
  hybrid  — outer loop: agent decides γ + simplex_scale + restart;
            inner loop: Nelder-Mead runs NM_STEPS_PER_ROUND steps per round.
  pure    — agent proposes each ACM triple directly (OPRO-style); no NM.

Both modes write a run_log.json for post-hoc analysis and comparison.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

LOG_FILE_PATH = Path(__file__).parent / "run.log"

# This driver runs on Windows where the console codec is often GBK, which cannot
# encode glyphs like ✓/★ used in log lines — an unguarded StreamHandler then
# raises UnicodeEncodeError on every such line. Force UTF-8 on stdout and fall
# back to backslashreplace so logging can never crash on a non-GBK character.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
except (AttributeError, ValueError):
    pass  # non-reconfigurable stream (e.g. redirected/captured) — leave as-is

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE_PATH, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger("main")

import numpy as np
from config import (
    INIT_PARAMS, MAX_ITERATIONS, CONVERGENCE_MAE, LOG_FILE, LLM_MODEL,
    PARAM_NAMES, NM_STEPS_PER_ROUND, NM_MAX_ROUNDS, NM_FATOL,
    OUTER_FTOL, OUTER_PATIENCE, MAX_ORCA_EVALS,
    AGENT_DOUBLE_CHECK, AGENT_DOUBLE_CHECK_MAX, N_ESCAPE_ATTEMPTS,
    ESCAPE_LOCAL_SCALE, ESCAPE_SEED, REFINE_PIN_SCALE,
)
from evaluator import evaluate
from agent import decide_meta, propose, confirm_convergence
from optimizer import build_simplex, run_round as nm_run_round
from utils import project_acm, ProposalError, parse_json_only, validate_proposal

MAX_PROPOSAL_RETRIES = 2
STAGNATION_WARN_AT   = 3
# Round 1 has no trajectory; a small model on an empty history returns garbage
# that then poisons round 2+ (the model copies the prior round's knobs). Seed
# round 1 with fixed, sane NM defaults and only invoke the agent once there is
# real history to react to.
SEED_META = {
    "gamma":         1.0,
    "simplex_scale": 0.3,
    "restart":       False,
    "diagnosis":     "seed: fixed first-round defaults (no trajectory yet)",
}
# Pure-mode plateau patience is in *iterations* (1 ORCA eval each), so it is a
# larger count than the hybrid OUTER_PATIENCE which is in *rounds* (~NM_STEPS each).
PURE_STAGNATION_PATIENCE = 5


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _parse_start_params(raw: str) -> dict:
    params = dict(INIT_PARAMS)
    for part in raw.split(","):
        k, v = part.strip().split("=")
        k = k.strip()
        if k not in params:
            raise argparse.ArgumentTypeError(f"Unknown parameter: {k}")
        params[k] = float(v)
    return params


def _json_default(o):
    """Coerce numpy scalars/arrays to native types for JSON serialization."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _write_log(path: Path, entries: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False, default=_json_default)
    )


def _accumulate_tokens(total: dict, usage: dict) -> None:
    for key in ("prompt", "completion", "total"):
        total[key] = total.get(key, 0) + usage.get(key, 0)


async def _eval_mae(params: dict) -> float:
    """Thin async wrapper: run evaluate() and return only the MAE scalar."""
    results = await evaluate(params)
    return results["MAE"]


def _project(arr: np.ndarray) -> np.ndarray:
    """project_acm as a pure-numpy callable for optimizer.py."""
    return project_acm(arr)


def _escape_center(incumbent: dict, jump: float, rng: np.random.Generator) -> dict:
    """Relocate the simplex center for an escape: displace the incumbent by a
    random vector of magnitude ~`jump` (the agent's escalating simplex_scale),
    then project to the feasible region. Unlike inflating the simplex in place,
    this moves sim[0] OFF the known minimum so NM can descend in a different
    basin instead of contracting straight back to the incumbent."""
    base = np.array([incumbent[k] for k in PARAM_NAMES], dtype=float)
    step = rng.uniform(-1.0, 1.0, size=base.shape) * jump
    moved = _project(base + step)
    return {k: round(float(v), 4) for k, v in zip(PARAM_NAMES, moved)}


# ---------------------------------------------------------------------------
# Hybrid mode: agent meta-controller + Nelder-Mead inner loop
# ---------------------------------------------------------------------------

async def _run_hybrid(
    start: dict,
    max_rounds: int,
    log_path: Path,
    budget: int = MAX_ORCA_EVALS,
    ftol: float = OUTER_FTOL,
    patience: int = OUTER_PATIENCE,
    agent_double_check: bool = AGENT_DOUBLE_CHECK,
    double_check_max: int = AGENT_DOUBLE_CHECK_MAX,
) -> None:
    log.info("  Mode: HYBRID (agent meta-controller + Nelder-Mead)")
    log.info(f"  Parameters: {PARAM_NAMES}")
    log.info(f"  NM steps/round: {NM_STEPS_PER_ROUND}  Max rounds: {max_rounds}")
    log.info(
        f"  Stop: explore-then-refine ladder ({N_ESCAPE_ATTEMPTS} escapes + refine, "
        f"Δbest<{ftol}) exhausted  OR  {budget} ORCA evals  OR  {max_rounds} rounds"
        + (f"  | agent double-check ON (≤{double_check_max} vetoes)"
           if agent_double_check else "")
    )

    params     = dict(start)
    best       = {"mae": float("inf"), "params": dict(params)}
    nm_rounds_log: list = []
    run_entries: list   = []
    token_totals: dict  = {"prompt": 0, "completion": 0, "total": 0}
    total_evals   = 0       # cumulative ORCA single-point evaluations (budget)
    flat_rounds   = 0       # consecutive rounds with Δbest < ftol (plateau)
    override_count = 0      # times the agent has vetoed a plateau stop
    pending_restart_scale = None  # set by a veto: force a restart next round
    # Explore-then-refine state (fed to the agent each round):
    rounds_since_improve   = 0    # rounds since best last improved by >= ftol
    restarts_since_improve = 0    # escape restarts spent on the current plateau
    last_simplex_scale     = SEED_META["simplex_scale"]
    rng = np.random.default_rng(ESCAPE_SEED)  # reproducible escape relocations
    status = "max_rounds"
    t_start = time.perf_counter()

    for round_idx in range(max_rounds):
        log.info(f"\n{'━' * 60}")
        log.info(f"  Round {round_idx + 1} / {max_rounds}  "
                 f"(evals {total_evals}/{budget})")
        t_round = time.perf_counter()

        # --- Meta-parameters: seed round 1, agent reacts thereafter ----------
        # phase reflects the explore-then-refine ladder from the counters the
        # agent is about to react to (pre-update), so the log matches the decision.
        # Phase keys on rounds_since_improve (always advances), NOT on restart
        # count — the agent may decline restart=True yet still escalate scale,
        # which is an escape in practice. This keeps refine_pin reachable.
        if round_idx == 0:
            phase = "seed"
        elif rounds_since_improve == 0:
            phase = "refine_local"
        elif rounds_since_improve <= N_ESCAPE_ATTEMPTS:
            phase = "escape"
        else:
            phase = "refine_pin"

        if round_idx == 0:
            meta = dict(SEED_META)
            log.info(f"  [seed] round 1 fixed defaults: γ={meta['gamma']}  "
                     f"scale={meta['simplex_scale']}  restart={meta['restart']}")
        else:
            log.info(f"  [phase] {phase}  (rounds_since_improve={rounds_since_improve}  "
                     f"escapes={restarts_since_improve}/{N_ESCAPE_ATTEMPTS})")
            meta, meta_usage = decide_meta(
                nm_rounds=nm_rounds_log,
                overall_best=best,
                round_number=round_idx,
                converged_result=None,
                search_state={
                    "rounds_since_improvement":   rounds_since_improve,
                    "restarts_since_improvement": restarts_since_improve,
                    "escape_budget":              N_ESCAPE_ATTEMPTS,
                    "last_simplex_scale":         last_simplex_scale,
                },
            )
            _accumulate_tokens(token_totals, meta_usage)

        # --- Build simplex (a pending double-check veto forces a restart) ----
        if pending_restart_scale is not None:
            meta = {**meta, "restart": True, "simplex_scale": pending_restart_scale}
            log.info(f"  ↩ Double-check override: restart from best, "
                     f"scale={pending_restart_scale}")
            pending_restart_scale = None

        # Per-phase simplex placement. The phase ladder is only meaningful if each
        # phase places the simplex differently — escape must RELOCATE (not inflate
        # in place, which NM contracts straight back), refine_pin must PIN with a
        # small simplex on the best (a small model won't shrink scale itself).
        if phase == "escape":
            jump = max(meta["simplex_scale"], ESCAPE_LOCAL_SCALE)
            center = _escape_center(best["params"], jump, rng)
            simplex_scale = ESCAPE_LOCAL_SCALE
            log.info(f"  ⤴ Escape: relocate center to {center}  "
                     f"(jump≈{jump}, local scale={simplex_scale})")
        elif phase == "refine_pin":
            center = best["params"]
            simplex_scale = REFINE_PIN_SCALE
            log.info(f"  ◎ Refine-pin: small simplex (scale={simplex_scale}) "
                     f"on best {center}")
        else:  # seed / refine_local
            center = best["params"] if meta["restart"] else params
            simplex_scale = meta["simplex_scale"]
            if meta["restart"]:
                log.info(f"  ↩ Restart from best known: {center}")

        simplex = build_simplex(
            center=center,
            param_names=PARAM_NAMES,
            scale=simplex_scale,
            project_fn=_project,
        )

        # --- Nelder-Mead round -----------------------------------------------
        nm_result = await nm_run_round(
            evaluate_fn=_eval_mae,
            simplex=simplex,
            param_names=PARAM_NAMES,
            project_fn=_project,
            gamma=meta["gamma"],
            max_steps=NM_STEPS_PER_ROUND,
            fatol=NM_FATOL,
        )
        params = nm_result.best_params
        total_evals += nm_result.n_evals

        prev_best_mae = best["mae"]  # global best BEFORE this round (inf on round 0)
        if nm_result.best_value < best["mae"]:
            best = {"mae": nm_result.best_value, "params": dict(params)}
            log.info(f"  ★ New best: MAE = {best['mae']:.3f} kcal/mol  params={params}")

        # Plateau tracking on the GLOBAL best (monotone non-increasing): a round
        # that does worse contributes zero gain and still counts as flat, so the
        # criterion is "best-so-far stopped improving by >= ftol" — Yu et al.'s
        # Δf < tol applied to the running objective.
        gain = prev_best_mae - best["mae"]   # >= 0 always; inf on round 0
        improved = gain >= ftol
        if gain < ftol:
            flat_rounds += 1
        else:
            flat_rounds = 0

        # Explore-then-refine bookkeeping. On a real improvement the plateau is
        # broken: reset both counters. Otherwise age the plateau and, if this
        # round was a restart, count it as a spent escape attempt.
        if improved:
            rounds_since_improve   = 0
            restarts_since_improve = 0
        else:
            rounds_since_improve += 1
            if meta["restart"]:
                restarts_since_improve += 1
        last_simplex_scale = meta["simplex_scale"]

        target_reached = best["mae"] <= CONVERGENCE_MAE  # annotation only

        round_record = {
            "round":              round_idx + 1,
            "gamma_used":         meta["gamma"],
            "simplex_scale_used": simplex_scale,      # actual NM simplex edge
            "agent_scale":        meta["simplex_scale"],  # agent value (escape: jump dist)
            "center":             center,             # where this round's simplex was placed
            "restart":            meta["restart"],
            "steps":              len(nm_result.history),
            "best_mae":           nm_result.best_value,
            "best_params":        nm_result.best_params,
            "gain":               None if prev_best_mae == float("inf") else round(gain, 4),
            "flat_rounds":        flat_rounds,
            "phase":              phase,
            "rounds_since_improvement":   rounds_since_improve,
            "restarts_since_improvement": restarts_since_improve,
            "cum_evals":          total_evals,
            "target_reached":     target_reached,  # logged, NOT a terminator
            "stagnated":          nm_result.stagnated,
            "n_evals":            nm_result.n_evals,
            "diagnosis":          meta["diagnosis"],
            "wall_time_s":        round(time.perf_counter() - t_round, 1),
        }
        nm_rounds_log.append(round_record)
        run_entries.append(round_record)
        _write_log(log_path, run_entries)

        if target_reached:
            log.info(
                f"  ✓ Annotation: best MAE {best['mae']:.3f} <= target "
                f"{CONVERGENCE_MAE} (not used as stop criterion)"
            )

        # --- Target-free stop: explore-then-refine ladder exhausted ----------
        # Don't stop on the first flat round — let the ladder play out: 1
        # refine_local + N_ESCAPE_ATTEMPTS escapes + 1 refine_pin. rounds_since_
        # improve (not flat_rounds) drives this so it's robust to the agent
        # declining to restart; `patience` is a user-settable floor.
        plateau_trigger = max(patience, N_ESCAPE_ATTEMPTS + 2)
        if rounds_since_improve >= plateau_trigger:
            if agent_double_check and override_count < double_check_max:
                verdict, dc_usage = confirm_convergence(
                    nm_rounds=nm_rounds_log,
                    overall_best=best,
                    flat_rounds=flat_rounds,
                    ftol=ftol,
                    override_budget_left=double_check_max - override_count,
                    escapes_tried=min(rounds_since_improve, N_ESCAPE_ATTEMPTS),
                    escape_budget=N_ESCAPE_ATTEMPTS,
                )
                _accumulate_tokens(token_totals, dc_usage)
                run_entries.append(
                    {"double_check": {**verdict, "round": round_idx + 1}}
                )
                _write_log(log_path, run_entries)

                if verdict["converged"]:
                    log.info(f"\n  Plateau CONFIRMED by agent: {verdict['diagnosis']}")
                    status = "plateau_confirmed"
                    break

                # Veto = "worth another full exploration": reset the ladder and
                # force a fresh escape restart with the agent's chosen scale.
                override_count += 1
                flat_rounds = 0
                rounds_since_improve   = 0
                restarts_since_improve = 0
                if verdict["restart"]:
                    pending_restart_scale = verdict["simplex_scale"]
                log.warning(
                    f"  Agent VETOED plateau stop "
                    f"({override_count}/{double_check_max}): {verdict['diagnosis']} "
                    f"— restarting ladder."
                )
            else:
                log.info(
                    f"\n  Plateau: no improvement for {rounds_since_improve} rounds "
                    f"after {restarts_since_improve} escape(s) + refine — converged."
                )
                status = "plateau"
                break

        if total_evals >= budget:
            log.info(
                f"\n  Budget exhausted: {total_evals} >= {budget} ORCA evals."
            )
            status = "budget_exhausted"
            break

    t_total = round(time.perf_counter() - t_start, 1)
    # Optional physical-validity annotation on the final best (agent gate).
    val_meta, val_usage = decide_meta(
        nm_rounds=nm_rounds_log,
        overall_best=best,
        round_number=len(nm_rounds_log),
        converged_result=best["params"],
    )
    _accumulate_tokens(token_totals, val_usage)
    log.info(
        f"  [agent/validate] physical_valid={val_meta.get('physical_valid')}  "
        f"| {val_meta['diagnosis']}"
    )
    run_entries.append({
        "final_validation": {
            "physical_valid": val_meta.get("physical_valid"),
            "diagnosis":      val_meta["diagnosis"],
            "target_reached": best["mae"] <= CONVERGENCE_MAE,
        }
    })
    _finish_summary(status, best, token_totals, t_total, log_path, run_entries)


# ---------------------------------------------------------------------------
# Pure-agent mode (ablation condition c)
# ---------------------------------------------------------------------------

async def _run_pure(start: dict, max_iter: int, log_path: Path) -> None:
    log.info("  Mode: PURE-AGENT (OPRO-style, agent proposes each triple)")

    acm = dict(start)
    history: list       = []
    run_entries: list   = []
    token_totals: dict  = {"prompt": 0, "completion": 0, "total": 0}
    best                = {"mae": float("inf"), "params": dict(acm), "iteration": 0}
    stagnation_count    = 0
    status = "max_iterations"
    t_start = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        t_iter = time.perf_counter()
        log.info(f"\n{'━' * 60}")
        log.info(f"  Iter {iteration} / {max_iter}")

        try:
            results = await evaluate(acm)
        except Exception as exc:
            log.error(f"  [eval] ORCA failed: {exc}")
            status = "orca_error"
            break

        mae = results["MAE"]
        log.info(
            f"  ACM_A={acm['ACM_A']:.4f}  ACM_B={acm['ACM_B']:.4f}  "
            f"ACM_C={acm['ACM_C']:.4f}  MAE={mae:.2f}"
        )

        if mae < best["mae"] - OUTER_FTOL:
            best = {"mae": mae, "params": dict(acm), "iteration": iteration}
            stagnation_count = 0
            log.info(f"  ★ New best: MAE = {mae:.2f} kcal/mol")
        else:
            if mae < best["mae"]:  # tiny improvement still records the best
                best = {"mae": mae, "params": dict(acm), "iteration": iteration}
            stagnation_count += 1
            if stagnation_count >= STAGNATION_WARN_AT:
                log.warning(f"  ⚠ {stagnation_count} non-improving iterations")

        if mae <= CONVERGENCE_MAE:  # annotation only — NOT a terminator
            log.info(
                f"  ✓ Annotation: MAE {mae:.2f} <= target {CONVERGENCE_MAE} "
                f"(not used as stop criterion)"
            )

        # Plateau stop: best MAE hasn't improved by >OUTER_FTOL for patience iters.
        if stagnation_count >= PURE_STAGNATION_PATIENCE:
            log.info(
                f"\n  Plateau: no >{OUTER_FTOL} improvement for "
                f"{stagnation_count} iterations — objective converged."
            )
            run_entries.append({
                "iteration": iteration, "params": acm, "mae": mae,
                "proposal": None, "wall_time_s": round(time.perf_counter() - t_iter, 1),
            })
            _write_log(log_path, run_entries)
            status = "plateau"
            break

        opt_ctx = {
            "convergence_target_kcal":        CONVERGENCE_MAE,
            "best_mae_so_far":                best["mae"],
            "iterations_without_improvement": stagnation_count,
        }
        proposal, usage = None, None
        for attempt in range(1, MAX_PROPOSAL_RETRIES + 2):
            try:
                proposal, usage = propose(acm, results, history, context=opt_ctx)
                break
            except (ProposalError, ValueError) as exc:
                log.warning(f"  [agent] attempt {attempt} failed: {exc}")
                if attempt > MAX_PROPOSAL_RETRIES:
                    log.error("  [agent] retries exhausted — keeping current params")
            except Exception as exc:
                log.error(f"  [agent] unexpected error: {exc}")
                break

        if usage:
            _accumulate_tokens(token_totals, usage)

        if proposal is not None:
            log.info(f"  Diagnosis: {proposal['diagnosis']}")
            if proposal.get("converged"):
                status = "agent_converged"
                run_entries.append({
                    "iteration": iteration, "params": acm, "mae": mae,
                    "proposal": proposal,
                    "wall_time_s": round(time.perf_counter() - t_iter, 1),
                })
                _write_log(log_path, run_entries)
                break
            acm = {k: proposal[k] for k in ("ACM_A", "ACM_B", "ACM_C")}

        run_entries.append({
            "iteration": iteration, "params": dict(acm), "mae": mae,
            "proposal": proposal, "token_usage": usage,
            "wall_time_s": round(time.perf_counter() - t_iter, 1),
        })
        _write_log(log_path, run_entries)

    t_total = round(time.perf_counter() - t_start, 1)
    _finish_summary(status, best, token_totals, t_total, log_path, run_entries)


# ---------------------------------------------------------------------------
# Shared finish
# ---------------------------------------------------------------------------

def _finish_summary(
    status: str,
    best: dict,
    token_totals: dict,
    t_total: float,
    log_path: Path,
    run_entries: list,
) -> None:
    log.info(f"\n{'=' * 60}")
    log.info("  Run complete")
    log.info(f"  Status      : {status}")
    log.info(f"  Best MAE    : {best['mae']:.3f} kcal/mol")
    log.info(f"  Best params : {best['params']}")
    log.info(
        f"  Tokens      : prompt={token_totals['prompt']}  "
        f"completion={token_totals['completion']}  total={token_totals['total']}"
    )
    log.info(f"  Wall time   : {t_total}s  ({t_total / 60:.1f} min)")
    log.info("=" * 60)

    summary = {
        "status":            status,
        "best_params":       best["params"],
        "best_mae":          best["mae"],
        "total_tokens":      token_totals,
        "total_wall_time_s": t_total,
    }
    run_entries.append({"summary": summary})
    _write_log(log_path, run_entries)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="ACM parameter optimization")
    parser.add_argument(
        "--mode", choices=["hybrid", "pure"], default="hybrid",
        help="hybrid = agent meta-controller + NM (default); pure = OPRO agent loop",
    )
    parser.add_argument(
        "--rounds", type=int, default=NM_MAX_ROUNDS,
        help=f"Max outer rounds for hybrid mode (default: {NM_MAX_ROUNDS})",
    )
    parser.add_argument(
        "--max-iter", type=int, default=MAX_ITERATIONS,
        help=f"Max iterations for pure mode (default: {MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--budget", type=int, default=MAX_ORCA_EVALS,
        help=f"Hybrid: cumulative ORCA-eval budget cap (default: {MAX_ORCA_EVALS})",
    )
    parser.add_argument(
        "--ftol", type=float, default=OUTER_FTOL,
        help=f"Hybrid: round-to-round Δbest plateau threshold (default: {OUTER_FTOL})",
    )
    parser.add_argument(
        "--patience", type=int, default=OUTER_PATIENCE,
        help=f"Hybrid: consecutive flat rounds before stop (default: {OUTER_PATIENCE})",
    )
    parser.add_argument(
        "--agent-double-check", action="store_true", default=AGENT_DOUBLE_CHECK,
        help="Hybrid: on plateau, let the agent confirm convergence or veto-and-restart",
    )
    parser.add_argument(
        "--double-check-max", type=int, default=AGENT_DOUBLE_CHECK_MAX,
        help=f"Hybrid: max agent vetoes of a plateau stop (default: {AGENT_DOUBLE_CHECK_MAX})",
    )
    parser.add_argument(
        "--start", type=str, default=None,
        metavar="ACM_A=F,ACM_B=F,ACM_C=F",
        help="Override starting parameters",
    )
    parser.add_argument(
        "--log", type=str, default=str(LOG_FILE),
        help="Path for run_log.json output",
    )
    args = parser.parse_args()

    start  = _parse_start_params(args.start) if args.start else dict(INIT_PARAMS)
    log_path = Path(args.log)

    log.info("=" * 60)
    log.info("  ACM Optimization")
    log.info(f"  Model    : {LLM_MODEL}")
    log.info(f"  Mode     : {args.mode}")
    log.info(f"  Start    : {start}")
    log.info(f"  Target   : MAE < {CONVERGENCE_MAE} kcal/mol (annotation only)")
    log.info("=" * 60)

    if args.mode == "hybrid":
        asyncio.run(_run_hybrid(
            start, args.rounds, log_path,
            budget=args.budget, ftol=args.ftol, patience=args.patience,
            agent_double_check=args.agent_double_check,
            double_check_max=args.double_check_max,
        ))
    else:
        asyncio.run(_run_pure(start, args.max_iter, log_path))


if __name__ == "__main__":
    main()
