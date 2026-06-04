---
marp: true
title: orca_acm — Weekly Progress
paginate: true
---

# orca_acm — Weekly Progress

**LLM meta-controller + Nelder–Mead for DFT functional optimization**

Week ending 2026-06-03

---

## Where we were

- **System:** hybrid optimizer — a small local LLM (qwen2.5-3b) steers a
  Nelder–Mead search over DFT functional parameters.
- **Phase 1 target:** 3-parameter ACM hybrid (`ACM_A/B/C`) vs. the **SAE6**
  atomization-energy benchmark.
- **Reward:** mean absolute error (MAE) against reference energies.
- **Status going in:** the loop ran end-to-end, but the parameters looked
  suspiciously static.

---

## Primer — what is Nelder–Mead?

A **derivative-free** optimizer — it only needs the *value* of the objective,
never its gradient. Perfect here: each MAE evaluation is a black-box ORCA run,
so there is no analytic ∂MAE/∂params.

- Keeps a **simplex**: N+1 points for N parameters
  (a triangle for 2 params, a tetrahedron for 3).
- Each step it evaluates the worst vertex and tries cheap geometric moves —
  **reflect, expand, contract, shrink** — to crawl downhill.

![w:520](img/nm_iteration.png)

> Chemistry analogy: like relaxing a molecular geometry with only energies and
> no forces — you probe nearby points and step toward lower energy.

---

## Primer — the catch that bit us

- Nelder–Mead is **strictly downhill**: it *always* keeps its best vertex and
  never accepts a worse one.
- Great for finding the **nearest** valley — but it has **no way to climb out**
  of one to look for a deeper minimum elsewhere (no basin-hopping).
- That single property is exactly what made our "escape" fail. ⟶

![w:420](img/nm_rosenbrock.gif)

<!-- The "amoeba" tumbling down the Rosenbrock valley — note it only ever
     settles into the basin it starts in. (Animation renders in HTML/Slidev;
     in PDF it shows the first frame.) -->


---

## The symptom

> "ABC is not updated since the first round."

- Rounds 2–5 returned **bit-identical** parameters
  (`0.2382 / 0.6257 / 0.9727`).
- Every round flagged `stagnated: true`.
- The "escape" mechanism kept escalating its `simplex_scale` (0.5 → 2.0) but
  changed nothing.

---

## Root cause — the escape was structurally inert

- Nelder–Mead is a **strict descent** method — it always keeps its best vertex.
- Every round rebuilt the simplex **centered on the incumbent** (`sim[0] = best`).
- → NM just contracts straight back to the same minimum.
- Inflating `simplex_scale` only adds far-flung vertices, which `project_acm`
  clamps to the box and NM then rejects.
- **Net effect:** "escape" = a bigger simplex around the *same* point.
  It could never basin-hop.

*(Caveat accepted: fast convergence on a 2-D landscape is itself normal —
the bug was that escape never actually searched elsewhere.)*

---

## The fix — escape *relocates*, refine *pins*

- Read the agent's `simplex_scale` as a **jump distance**, not a simplex size.
- Displace the center **away** from the incumbent (seeded RNG for
  reproducibility), then build a *normal small* local simplex there.
- Track a **global `best`** separately, so exploring a worse basin loses nothing.
- `refine_pin`: programmatically force a small simplex (the 3B won't shrink
  itself reliably).

```python
def _escape_center(incumbent, jump, rng):
    base = np.array([incumbent[k] for k in PARAM_NAMES])
    moved = _project(base + rng.uniform(-1, 1, base.shape) * jump)
    return {k: round(float(v), 4) for k, v in zip(PARAM_NAMES, moved)}
```

---

## Strategic pivot — Phase 2

The 3-param / SAE6 problem is **saturated**: the landscape is ~unimodal and the
LLM's categorical judgment is never exercised.

> "Looks like we need to proceed to a more complicated functional type."

**Decision (with the user):**
- Move to **functional-form selection** — the agent picks the functional
  *family* **and** tunes its continuous params.
- Benchmark: a **GMTKN55 subset** — **G2RC** reaction energies.
- References: **fetched from the published source** (Grimme-lab repo).

---

## Phase 2 design — a bilevel problem

| Level | Decision | Owner |
|-------|----------|-------|
| Outer | Functional **form** ∈ {GH, RSH, mGGA} | **LLM (categorical)** |
| Outer | Meta: γ, simplex scale, restart | LLM |
| Inner | Continuous params of the chosen form | Nelder–Mead |

- Dimensionality **changes** when the form switches → `best` must track
  `{form, params, mae}`.
- This is the decision an LLM can make that a numeric optimizer cannot.

---

## What was built this week

- **`functionals.py`** — form abstraction (`FunctionalForm`: name, param names,
  ORCA renderer, defaults) for GH / RSH / mGGA.
- **`probe_forms.py`** — Step-0 de-risk: ran H₂O × 3 forms × 2 param sets on the
  pod; **all three verified parameter-responsive**.
- **`gmtkn55_g2rc.py`** — real benchmark: **47 species, 25 reactions**, W2-F12
  references, fetched & parsed from the official GMTKN55 repo.
- **`g2rc_evaluator.py`** — async objective: renders one method block, runs 47
  single-points concurrently, returns MAE.
- Verified ORCA 6.1.1 `%method` decks for all three forms (manual + on-pod).

---

## Validation — the new pipeline works

**End-to-end check:** GH form with B3LYP-default params on G2RC

> **MAE = 4.981 kcal/mol** — matches literature (~5 kcal/mol)

- Confirms geometries, stoichiometry, ORCA rendering, and MAE math are all
  correct.
- Worst reactions surfaced for inspection (errors ~10–11 kcal/mol), as expected
  for a base hybrid.

---

## Next steps

- **Step 3 — agent action space:** add categorical `functional_form` to
  `MetaDecision`; rewrite the prompt; "switch form" becomes an escape move.
- **Step 4 — outer-loop integration:** generalize `main.py` to
  `(form, params)` + `evaluate_g2rc`; rebuild simplex on form switch;
  `best` tracks `{form, params, mae}`.
- **Two open decisions:**
  - Basis strategy — def2-SVP during search + def2-TZVP final validation,
    vs. all-TZVP (~50 min/round).
  - How "switch form" slots into the explore→refine ladder.
- *Optional:* bump LLM to 7B/14B if the 3B struggles with the categorical call.

---

# Backup

---

## Cost profile (G2RC)

- One evaluation = **47 species** (benzene / S-compounds at def2-TZVP up to
  ~105 s each) ≈ **2–3 min**.
- One NM round (~20 evals) ≈ **45–60 min**.
- Mitigations: SVP-during-search, reaction sub-subset, or fewer steps/round.

---

## Infra

- plink + Pageant → `zhang@130.54.50.100` → `kubectl exec`:
  - `zhang-orca` (CPU, ORCA 6.1.1)
  - `zhang-ollama` (GPU, qwen2.5-3b via Ollama)
- ORCA needs only Pageant+plink; Ollama needs the 11434 port-forward.
- Pods are non-persistent (emptyDir, `restartPolicy: Never`) by design.
