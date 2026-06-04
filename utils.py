"""
Utility functions for the ACM optimization workflow.

parse_json_only      — ported from client_helpers.py (D:/brick/D/20260217/working/)
extract_total_energy — ported from server_helpers.py
ProposalError        — exception for invalid agent proposals
validate_proposal    — validates and coerces agent output dict
"""

from __future__ import annotations
import json
import math
import logging
import re
from typing import Optional

log = logging.getLogger(__name__)


def parse_json_only(content: str) -> dict:
    """Extract and parse the first JSON object from model output.

    Handles:
    - Plain JSON
    - JSON wrapped in ```json ... ``` fences
    - <think>...</think> reasoning blocks (qwen / deepseek models)
    - Preamble / postamble text around the JSON object
    """
    content = content.strip()

    # Strip <think>...</think> reasoning blocks
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    # Strip ``` code fences
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", content, re.DOTALL)
    if fence:
        content = fence.group(1).strip()

    # Fast path: content is already valid JSON
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Slow path: find the first top-level { ... } block using brace counting
    start = content.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model output:\n{content[:300]}")

    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(content[start:], start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(content[start: i + 1])

    raise ValueError(f"Unmatched braces in model output:\n{content[:300]}")


class ProposalError(ValueError):
    """Raised when the agent response cannot be parsed into valid ACM parameters."""


def validate_proposal(raw: str, data: dict) -> dict:
    """
    Validate and coerce an agent proposal dict into clean ACM parameters.

    Checks (in order):
      1. Top-level value is a dict
      2. Required keys ACM_A / ACM_B / ACM_C are present
      3. Each parameter can be coerced to float
      4. No value is NaN or Inf
      5. diagnosis key present (warning only — not fatal)

    Returns a new dict with float-coerced parameters and a diagnosis string.
    Raises ProposalError (with the raw agent output logged) on any hard failure.
    """
    if not isinstance(data, dict):
        log.error(f"  [validate] response is not a dict (got {type(data).__name__})")
        log.error(f"  [validate] raw output:\n{raw}")
        raise ProposalError(f"Expected dict, got {type(data).__name__}")

    missing = [k for k in ("ACM_A", "ACM_B", "ACM_C") if k not in data]
    if missing:
        log.error(f"  [validate] missing keys: {missing}")
        log.error(f"  [validate] raw output:\n{raw}")
        raise ProposalError(f"Missing required keys: {missing}")

    coerced: dict = {}
    for key in ("ACM_A", "ACM_B", "ACM_C"):
        val = data[key]
        try:
            val = float(val)
        except (TypeError, ValueError):
            log.error(f"  [validate] {key} = {val!r} cannot be converted to float")
            log.error(f"  [validate] raw output:\n{raw}")
            raise ProposalError(f"{key} is not numeric: {val!r}")
        if not math.isfinite(val):
            log.error(f"  [validate] {key} = {val} is not finite")
            log.error(f"  [validate] raw output:\n{raw}")
            raise ProposalError(f"{key} is not finite: {val}")
        coerced[key] = val

    if "diagnosis" not in data:
        log.warning("  [validate] 'diagnosis' key missing — continuing without it")
        coerced["diagnosis"] = ""
    else:
        coerced["diagnosis"] = str(data["diagnosis"])

    # Optional convergence flag — agent may declare "converged": true
    if "converged" in data:
        try:
            coerced["converged"] = bool(data["converged"])
        except (TypeError, ValueError):
            log.warning(
                f"  [validate] 'converged' value {data['converged']!r} "
                "is not bool-coercible — ignoring"
            )

    return coerced


def project_acm(arr: "np.ndarray") -> "np.ndarray":
    """Project an ACM parameter array to the feasible region.

    Constraints:
      ACM_A, ACM_B, ACM_C ∈ [0, 1]
      ACM_A + ACM_B ≤ 1.0  (Slater exchange gets the remainder)

    Works for 3-element arrays (ACM only) and 4-element arrays (ACM + ω).
    For the 4-element case the 4th element (ω) is clamped to [0.05, 1.0].
    """
    import numpy as np
    arr = np.clip(arr.copy(), 0.0, 1.0)
    if arr[0] + arr[1] > 1.0:
        scale = 1.0 / (arr[0] + arr[1])
        arr[0] *= scale
        arr[1] *= scale
    if len(arr) == 4:
        arr[3] = float(np.clip(arr[3], 0.05, 1.0))
    return arr


def validate_meta_decision(raw: str, data: dict) -> dict:
    """
    Validate an agent MetaDecision dict.

    Required keys: gamma, simplex_scale, restart, diagnosis
    Optional keys: physical_valid

    Returns a cleaned dict with type-coerced values.
    Raises ProposalError on hard validation failure.
    """
    if not isinstance(data, dict):
        log.error(f"  [validate_meta] not a dict: {type(data).__name__}")
        raise ProposalError(f"MetaDecision expected dict, got {type(data).__name__}")

    cleaned: dict = {}

    # gamma: float in [0.1, 5.0]
    if "gamma" not in data:
        log.warning("  [validate_meta] 'gamma' missing — using default 1.0")
        cleaned["gamma"] = 1.0
    else:
        try:
            g = float(data["gamma"])
        except (TypeError, ValueError):
            raise ProposalError(f"gamma not numeric: {data['gamma']!r}")
        import math
        if not math.isfinite(g):
            raise ProposalError(f"gamma not finite: {g}")
        cleaned["gamma"] = max(0.1, min(5.0, g))
        if cleaned["gamma"] != g:
            log.warning(f"  [validate_meta] gamma {g} clamped to {cleaned['gamma']}")

    # simplex_scale: float in [0.01, 2.0]
    if "simplex_scale" not in data:
        log.warning("  [validate_meta] 'simplex_scale' missing — using default 0.1")
        cleaned["simplex_scale"] = 0.1
    else:
        try:
            s = float(data["simplex_scale"])
        except (TypeError, ValueError):
            raise ProposalError(f"simplex_scale not numeric: {data['simplex_scale']!r}")
        import math
        if not math.isfinite(s):
            raise ProposalError(f"simplex_scale not finite: {s}")
        cleaned["simplex_scale"] = max(0.01, min(2.0, s))

    # restart: bool
    if "restart" not in data:
        cleaned["restart"] = False
    else:
        try:
            cleaned["restart"] = bool(data["restart"])
        except (TypeError, ValueError):
            cleaned["restart"] = False

    # diagnosis: str
    cleaned["diagnosis"] = str(data.get("diagnosis", ""))

    # physical_valid: optional bool
    if "physical_valid" in data and data["physical_valid"] is not None:
        try:
            cleaned["physical_valid"] = bool(data["physical_valid"])
        except (TypeError, ValueError):
            cleaned["physical_valid"] = None
    else:
        cleaned["physical_valid"] = None

    return cleaned


def extract_total_energy(output_text: str) -> Optional[float]:
    """Parse 'FINAL SINGLE POINT ENERGY' from ORCA output (Eh).

    Searches in reverse so the last occurrence wins (relevant for
    geometry optimisations or multi-step jobs).
    """
    for line in reversed(output_text.splitlines()):
        if "FINAL SINGLE POINT ENERGY" in line.upper():
            try:
                return float(line.split()[-1])
            except Exception:
                return None
    return None
