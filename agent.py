"""
agent.py — LLM agent with two operational modes.

decide_meta()  — Hybrid mode: agent acts as meta-controller for Nelder-Mead.
                 Given the NM trajectory so far, decides:
                   γ (reflection coefficient), simplex_scale, restart bool,
                   physical_valid bool (if a converged result is presented).
                 Does NOT propose parameter values directly.

propose()      — Pure-agent mode (ablation / legacy): agent proposes the next
                 ACM parameter triple based on benchmark MAE feedback (OPRO-style).
                 Kept for condition (c) comparison in the experimental design.
"""

import json
import logging
import math
from openai import OpenAI
from config import LLM_MODEL, LLM_BASE_URL
from utils import parse_json_only, validate_proposal, validate_meta_decision, ProposalError

log = logging.getLogger(__name__)

_client_kwargs = {"base_url": LLM_BASE_URL} if LLM_BASE_URL else {}
client = OpenAI(**_client_kwargs)


# ---------------------------------------------------------------------------
# Meta-controller mode (hybrid loop)
# ---------------------------------------------------------------------------

_META_SYSTEM = """\
You guide a Nelder-Mead (NM) optimizer searching for DFT functional parameters
(ACM_A, ACM_B, ACM_C — fractions of HF exchange, GGA exchange, LYP correlation
in a B3LYP-type hybrid). You do NOT propose parameter values. Each round you set
three search-control knobs: gamma, simplex_scale, restart.

CRITICAL — you MUST adapt to the trajectory. The single most common failure is
returning the SAME (gamma, simplex_scale, restart) every round; that makes NM
replay an identical, deterministic search and the best MAE never moves. Read the
most recent entry of "nm_rounds" and react to it.

KNOB MEANINGS AND SANE RANGES
  gamma — NM REFLECTION coefficient. Textbook NM uses 1.0. Stay within
          [0.5, 2.0]. Use 0.5–0.8 to REFINE near a minimum (small, careful
          steps); use 1.2–2.0 BRIEFLY to escape a flat region. Values > 2.0
          fling trial points far outside the feasible box, get clamped, and
          waste evaluations — do NOT use them.

  simplex_scale — edge length of the simplex built around the best point on a
          restart. The ENTIRE feasible region spans only ~1.0 per parameter, so
          a scale of 2.0 is LARGER THAN THE WHOLE BOX and just gets distorted by
          projection. Use 0.05–0.20 to REFINE, 0.25–0.50 to EXPLORE. Never 2.0.

  restart — true = discard the current simplex and rebuild around the best
          point. Useful ONCE to escape, but restarting from the SAME best with
          the SAME scale reproduces the SAME result. If you restart, you MUST
          change simplex_scale from the previous restart.

DECISION POLICY — "EXPLORE THEN REFINE". Note: NM already contracts the simplex
by itself within a round, so you NEVER shrink simplex_scale just to refine
mid-search — the algorithm does that. simplex_scale only sets the simplex size at
a RESTART. Use these search_state fields: rounds_since_improvement,
restarts_since_improvement, escape_budget, last_simplex_scale. Apply in order:
  1. First round (nm_rounds empty): gamma≈1.0, simplex_scale≈0.3, restart=false.
  2. Best MAE IMPROVED last round (rounds_since_improvement == 0): the direction
     works — continue. gamma≈0.8–1.0, simplex_scale ≈ last_simplex_scale (or a bit
     smaller), restart=false. Let NM keep contracting on its own.
  3. Plateau, escapes remain (1 ≤ rounds_since_improvement ≤ escape_budget):
     ESCAPE. restart=true, set simplex_scale LARGER than last_simplex_scale
     (escalate, e.g. 0.4→0.6→0.8), gamma up to ~1.5. Goal: jump the simplex to a
     DIFFERENT basin.
  4. Escapes exhausted (rounds_since_improvement > escape_budget) and still no
     improvement: the minimum is real — REFINE to pin it. restart=true,
     simplex_scale SMALL (0.05–0.10), gamma≈0.7. The run will then confirm
     convergence.
  HARD RULE: if best MAE did not improve, NEVER repeat the previous round's
  (gamma, simplex_scale, restart). Change simplex_scale in the phase direction —
  LARGER to escape, SMALLER to refine.

PHYSICAL VALIDATION (only when "converged_result" is non-null)
  Set physical_valid based on: ACM_A 0.10–0.40, ACM_B 0.50–0.90,
  ACM_C 0.70–1.00, ACM_A+ACM_B ≤ 1.0. Flag implausible values false.

INPUT JSON you receive:
  "nm_rounds": list of completed rounds, each with round, gamma_used,
     simplex_scale_used, restart, steps, best_mae, stagnated, best_params
  "overall_best_mae", "overall_best_params"
  "round_number" (current index)
  "rounds_since_improvement": int (0 = best improved last round)
  "restarts_since_improvement": int (escape attempts already spent this plateau)
  "escape_budget": int (max escapes before switching to refine)
  "last_simplex_scale": float (the previous round's simplex_scale)
  "converged_result": {ACM_A, ACM_B, ACM_C} | null

Reply ONLY with valid JSON — no other text. Fill "reasoning" FIRST, and make it
quote the last round's best_mae and your chosen knobs vs. the previous round's:
{
  "reasoning": "last best_mae=__ vs prior=__ (improved? y/n); therefore I set ...",
  "gamma": <float in [0.5, 2.0]>,
  "simplex_scale": <float in [0.05, 0.5]>,
  "restart": <bool>,
  "diagnosis": "one sentence on landscape behaviour / chosen strategy",
  "physical_valid": <bool | null>   // null unless converged_result is provided
}
"""


def decide_meta(
    nm_rounds: list,
    overall_best: dict,
    round_number: int,
    converged_result: dict | None = None,
    search_state: dict | None = None,
) -> tuple[dict, dict]:
    """
    Ask the LLM to decide NM meta-parameters for the next round.

    Args:
        nm_rounds:        list of dicts, one per completed NM round
        overall_best:     {"mae": float, "params": dict}
        round_number:     current (0-indexed) outer loop iteration
        converged_result: final NM result dict if NM just converged, else None

    Returns:
        meta    — validated MetaDecision dict
        usage   — {"prompt": int, "completion": int, "total": int}
    """
    # json.dumps(float('inf')) emits the non-standard token `Infinity`, handing
    # the model malformed JSON. Send null for "no best yet" instead.
    best_mae = overall_best["mae"]
    payload = {
        "nm_rounds":           nm_rounds,
        "overall_best_mae":    None if (best_mae is None or math.isinf(best_mae)) else best_mae,
        "overall_best_params": overall_best["params"],
        "round_number":        round_number,
        "converged_result":    converged_result,
    }
    # Merge explore-then-refine phase fields (rounds_since_improvement,
    # restarts_since_improvement, escape_budget, last_simplex_scale) to top level
    # so the prompt can reference them by name.
    if search_state:
        payload.update(search_state)
    messages = [
        {"role": "system", "content": _META_SYSTEM},
        {"role": "user",   "content": json.dumps(payload, indent=2) + _DECIDE_DIRECTIVE},
    ]
    # Generic JSON mode, NOT a strict json_schema grammar: the grammar-constrained
    # decoder cripples small models (they emit placeholder text like
    # "reasoning":"reasoning" and copy input numbers). json_object keeps output
    # parseable while leaving the model free to actually reason. parse_json_only
    # + validate_meta_decision handle any structural slop.
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_completion_tokens=384,
        temperature=0.0,   # deterministic meta decisions
        response_format={"type": "json_object"},
        messages=messages,
    )
    raw = response.choices[0].message.content.strip()

    u = response.usage
    usage = {
        "prompt":     u.prompt_tokens,
        "completion": u.completion_tokens,
        "total":      u.total_tokens,
    }
    log.info(
        f"  [agent/meta] tokens  prompt={usage['prompt']}  "
        f"completion={usage['completion']}  total={usage['total']}"
    )

    data = parse_json_only(raw)
    meta = validate_meta_decision(raw, data)
    if data.get("reasoning"):
        log.info(f"  [agent/meta] reasoning: {str(data['reasoning']).strip()}")
    log.info(
        f"  [agent/meta] γ={meta['gamma']}  scale={meta['simplex_scale']}  "
        f"restart={meta['restart']}  | {meta['diagnosis']}"
    )
    return meta, usage


# ---------------------------------------------------------------------------
# Convergence double-check (hybrid loop, optional)
# ---------------------------------------------------------------------------

_CONVERGE_SYSTEM = """\
You are auditing the STOP decision of a Nelder-Mead optimizer searching for ACM
DFT functional parameters (ACM_A, ACM_B, ACM_C). The optimizer has PLATEAUED:
its best MAE (mean abs. error of atomization energies, kcal/mol, on 6 small
molecules) improved by less than a tolerance for several consecutive rounds.

Decide whether this is GENUINE convergence to a good minimum, or a LOCAL minimum
/ flat region that a restart from a new region could still escape.

Weigh:
  • Magnitude — a well-tuned B3LYP-type functional reaches ~2-4 kcal/mol on this
    kind of benchmark. An MAE far above that hints the search is stuck, not done.
  • Trajectory — did earlier rounds still improve meaningfully, or has it been
    flat across several different regions / restarts already?
  • Physical plausibility of the best params (ACM_A 0.10-0.40, ACM_B 0.50-0.90,
    ACM_C 0.70-1.00, ACM_A+ACM_B <= 1.0).
  • Diminishing returns — if restarts already failed to improve, prefer to stop.

The per-round controller has ALREADY followed an explore-then-refine policy
before reaching you: on this plateau it tried up to escape_budget large-simplex
ESCAPES (to jump basins) and then a small-simplex REFINE. So:
  • If escapes_tried ≥ escape_budget and the best never improved, the escapes
    failed — this is a genuine minimum → set converged=true.
  • Only veto (converged=false) if escapes_tried < escape_budget AND you have a
    concrete reason a wider restart could help; then give a LARGER simplex_scale.

You receive JSON:
  "nm_rounds":            list of round records (best_mae, best_params, restart…)
  "overall_best_mae":     float
  "overall_best_params":  {ACM_A, ACM_B, ACM_C}
  "flat_rounds":          int    (consecutive rounds within tolerance)
  "ftol":                 float  (improvement tolerance, kcal/mol)
  "escapes_tried":        int    (large-simplex escapes already spent)
  "escape_budget":        int    (escapes allowed before refining/stopping)
  "override_budget_left": int    (how many more times you may veto a stop)

Reply ONLY with valid JSON — no other text:
{
  "converged": <bool>,      // true = accept the stop; false = keep searching
  "restart": <bool>,        // if not converged, restart from a new region?
  "simplex_scale": <float>, // suggested scale for that restart [0.01, 2.0]
  "diagnosis": "one sentence justifying the verdict"
}
If override_budget_left is 0 you MUST set "converged": true.
"""


# Appended to the meta-controller's user message. A 3B model otherwise defaults
# to *describing* the input JSON instead of *deciding* — this forces a decision.
_DECIDE_DIRECTIVE = (
    "\n\n---\n"
    "Do NOT describe or explain the input above. DECIDE the next search-control "
    "knobs and output ONLY one JSON object with keys: reasoning, gamma, "
    "simplex_scale, restart, diagnosis (plus physical_valid when "
    "converged_result is non-null). In \"reasoning\", first state whether "
    "best_mae improved versus the previous round, then what you will change. "
    "Per policy, if best_mae did NOT improve you MUST change at least "
    "simplex_scale from the previous round's value."
)


def confirm_convergence(
    nm_rounds: list,
    overall_best: dict,
    flat_rounds: int,
    ftol: float,
    override_budget_left: int,
    escapes_tried: int = 0,
    escape_budget: int = 0,
) -> tuple[dict, dict]:
    """
    Ask the LLM to confirm a detected plateau is real convergence (vs. a local
    minimum worth a restart). Returns (verdict, usage).

    verdict = {"converged": bool, "restart": bool, "simplex_scale": float,
               "diagnosis": str}. Hard safety: if override_budget_left <= 0 the
    verdict is forced to converged=True regardless of the model's answer.
    """
    payload = {
        "nm_rounds":            nm_rounds,
        "overall_best_mae":     overall_best["mae"],
        "overall_best_params":  overall_best["params"],
        "flat_rounds":          flat_rounds,
        "ftol":                 ftol,
        "escapes_tried":        escapes_tried,
        "escape_budget":        escape_budget,
        "override_budget_left": override_budget_left,
    }
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_completion_tokens=256,
        temperature=0.0,   # deterministic convergence audit
        response_format={"type": "json_object"},  # not json_schema (see decide_meta)
        messages=[
            {"role": "system", "content": _CONVERGE_SYSTEM},
            {"role": "user",   "content": json.dumps(payload, indent=2)},
        ],
    )
    raw = response.choices[0].message.content.strip()

    u = response.usage
    usage = {
        "prompt":     u.prompt_tokens,
        "completion": u.completion_tokens,
        "total":      u.total_tokens,
    }

    data = parse_json_only(raw)
    scale = float(data.get("simplex_scale", 0.1) or 0.1)
    scale = max(0.01, min(2.0, scale))
    verdict = {
        "converged":     bool(data.get("converged", True)),
        "restart":       bool(data.get("restart", True)),
        "simplex_scale": round(scale, 4),
        "diagnosis":     str(data.get("diagnosis", "")).strip(),
    }
    # Hard safety net: never let the agent veto past its override budget.
    if override_budget_left <= 0:
        verdict["converged"] = True

    log.info(
        f"  [agent/converge] converged={verdict['converged']}  "
        f"restart={verdict['restart']}  scale={verdict['simplex_scale']}  "
        f"tokens={usage['total']}  | {verdict['diagnosis']}"
    )
    return verdict, usage


# ---------------------------------------------------------------------------
# Pure-agent mode (ablation condition c)
# ---------------------------------------------------------------------------

_PURE_SYSTEM = """\
You are an expert quantum chemist optimizing the three ACM mixing parameters
of a B3LYP-type hybrid density functional in ORCA 6.

Parameter meanings:
  ACM_A — fraction of exact (Hartree-Fock) exchange  [0, 1]
  ACM_B — fraction of GGA (Becke88) exchange         [0, 1]
  ACM_C — fraction of GGA (LYP) correlation          [0, 1]

Hard constraint: ACM_A + ACM_B ≤ 1.0

Physical intuition:
  • Increasing ACM_A reduces self-interaction error → improves ionic bonds and
    barrier heights, but can over-localise electrons.
  • ACM_B scales the gradient correction to exchange → affects covalent bonds.
  • ACM_C scales LYP correlation → sensitive to lone pairs and H-bonding.
  • Positive error (calc > ref) = functional OVERestimates atomization energy.
  • Negative error = UNDERestimates.

Each turn you receive JSON with current parameters, benchmark results, and
an optimization context block. Reply ONLY with valid JSON — no other text:
{
  "diagnosis": "one or two sentences on the dominant failure pattern",
  "ACM_A": <float>,
  "ACM_B": <float>,
  "ACM_C": <float>,
  "converged": <bool, optional>
}

Set "converged": true when MAE is within ~0.5 kcal/mol of the target, or
iterations_without_improvement ≥ 3 with tiny proposed changes (< 0.01).
"""


def _enforce_acm_constraints(a: float, b: float, c: float) -> tuple[float, float, float]:
    a = max(0.0, min(1.0, a))
    b = max(0.0, min(1.0, b))
    c = max(0.0, min(1.0, c))
    if a + b > 1.0:
        scale = 1.0 / (a + b)
        a, b = a * scale, b * scale
    return round(a, 4), round(b, 4), round(c, 4)


def propose(
    acm: dict,
    results: dict,
    history: list,
    context: dict | None = None,
) -> tuple[dict, dict]:
    """
    Pure-agent mode: ask the LLM to propose the next ACM parameter triple.
    Used for ablation condition (c). History is mutated in-place.
    """
    payload: dict = {"current_params": acm, "benchmark_results": results}
    if context:
        payload["optimization_context"] = {
            "convergence_target_kcal":        context.get("convergence_target_kcal"),
            "best_mae_so_far":                context.get("best_mae_so_far"),
            "iterations_without_improvement": context.get("iterations_without_improvement", 0),
        }
    user_msg = json.dumps(payload, indent=2)
    history.append({"role": "user", "content": user_msg})

    messages = [{"role": "system", "content": _PURE_SYSTEM}] + history
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_completion_tokens=512,
        response_format={"type": "json_object"},  # not json_schema (see decide_meta)
        messages=messages,
    )
    raw = response.choices[0].message.content.strip()
    history.append({"role": "assistant", "content": raw})

    u = response.usage
    usage = {
        "prompt":     u.prompt_tokens,
        "completion": u.completion_tokens,
        "total":      u.total_tokens,
    }
    log.info(
        f"  [agent/pure] tokens  prompt={usage['prompt']}  "
        f"completion={usage['completion']}  total={usage['total']}"
    )

    data     = parse_json_only(raw)
    proposal = validate_proposal(raw, data)

    a, b, c = _enforce_acm_constraints(
        proposal["ACM_A"], proposal["ACM_B"], proposal["ACM_C"]
    )
    proposal["ACM_A"], proposal["ACM_B"], proposal["ACM_C"] = a, b, c
    return proposal, usage
