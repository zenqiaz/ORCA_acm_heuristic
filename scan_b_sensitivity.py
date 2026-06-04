"""Correct B-sensitivity scan: vary ACM_B alone at fixed (ACM_A, ACM_C) and see
how SAE6 MAE responds. This tests whether ACM_B (the exchange gradient-correction
scale, an INDEPENDENT DOF per ORCA 3.4.4 eq 3.5) is a stiff or sloppy direction —
the right way to ask the question, vs. the discarded A+B=1 collapse.

Two anchors:
  opt   : the 3-param SAE6 optimum (A=0.2382, C=0.9727), B* was 0.6257
  b3lyp : the B3LYP start point     (A=0.20,  C=0.81),   B  = 0.72
Raw ACM passed straight to evaluate() (no projection), so B is the only variable.
"""
import asyncio
import json
import logging

from evaluator import evaluate

logging.basicConfig(level=logging.WARNING)

ANCHORS = {
    "opt":   {"ACM_A": 0.2382, "ACM_C": 0.9727, "B_star": 0.6257},
    "b3lyp": {"ACM_A": 0.20,   "ACM_C": 0.81,   "B_star": 0.72},
}
B_VALS = [0.0, 0.2, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00]


async def scan_anchor(name: str, anchor: dict) -> dict:
    a, c = anchor["ACM_A"], anchor["ACM_C"]
    curve = []
    for b in B_VALS:
        res = await evaluate({"ACM_A": a, "ACM_B": b, "ACM_C": c})
        curve.append((b, res["MAE"]))
        print(f"  [{name}] A={a} B={b:.2f} C={c} -> MAE={res['MAE']}")
    maes = [m for _, m in curve]
    b_best, m_best = min(curve, key=lambda t: t[1])
    # flatness: MAE spread within +/-0.2 of the best B
    near = [m for b, m in curve if abs(b - b_best) <= 0.2]
    return {
        "anchor": name, "A": a, "C": c,
        "curve": [{"B": b, "MAE": m} for b, m in curve],
        "B_min_MAE": b_best, "min_MAE": m_best,
        "MAE_range_full": round(max(maes) - min(maes), 3),
        "MAE_range_within_0.2_of_min": round(max(near) - min(near), 3),
    }


async def main():
    out = {}
    for name, anchor in ANCHORS.items():
        print(f"=== anchor {name}: A={anchor['ACM_A']} C={anchor['ACM_C']} "
              f"(prior B*={anchor['B_star']}) ===")
        out[name] = await scan_anchor(name, anchor)
        print()

    print("=== B-sensitivity summary ===")
    for name, r in out.items():
        print(f"  {name}: min MAE {r['min_MAE']} at B={r['B_min_MAE']}; "
              f"MAE swing over full B[0,1]={r['MAE_range_full']}, "
              f"within ±0.2 of min={r['MAE_range_within_0.2_of_min']} kcal/mol")
    with open("scan_b_sensitivity_result.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
