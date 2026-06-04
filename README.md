# ORCA ACM Heuristic

**A hybrid LLM + Nelder–Mead optimizer for DFT exchange–correlation functional parameters.**

A small local LLM acts as a *meta-controller* for a Nelder–Mead (NM) search that
tunes the parameters of an ACM hybrid density functional against a chemistry
benchmark. The LLM does not propose parameter values directly — each outer round
it sets NM's search-control knobs (reflection coefficient γ, simplex scale,
restart) and, in Phase 2, makes the **categorical** decision a numerical optimizer
cannot: which *functional form* to use. [ORCA](https://www.faccts.de/orca/)
computes the energies; the reward is the mean absolute error (MAE) versus
reference data.

```
            ┌─────────────────────────┐   knobs: γ, simplex scale, restart,
   LLM ────►│  meta-controller (LLM)  │   + functional form  (Phase 2)
            └───────────┬─────────────┘
                        │  per round
            ┌───────────▼─────────────┐   continuous search over
            │     Nelder–Mead         │   ACM params within the chosen form
            └───────────┬─────────────┘
                        │  each trial point
            ┌───────────▼─────────────┐   single-point energies in a
            │   ORCA (remote pod)     │   Kubernetes pod via SSH
            └───────────┬─────────────┘
                        │
                   MAE vs benchmark  ──►  reward
```

## Why

A continuous optimizer can tune numbers but cannot decide *which functional
family* to tune. An LLM can. This project tests whether an LLM meta-controller
adds value over (a) pure numerical Nelder–Mead and (b) a pure-LLM proposer
(OPRO-style), with the categorical functional-form choice as the LLM's
irreplaceable contribution.

## The ACM action space

Per the ORCA manual §3.4.4 (eq 3.5):
`E_XC = a·E_X^HF + (1−a)·E_X^LSD + b·E_X^GGA + E_C^LSD + c·E_C^GGA`

| Parameter | `Scal*` keyword | Meaning |
|-----------|-----------------|---------|
| `ACM_A` (`a`) | `ScalHFX` | fraction of exact (Hartree–Fock) exchange |
| `ACM_B` (`b`) | `ScalDFX` | scale of the **GGA exchange gradient correction** |
| `ACM_C` (`c`) | `ScalGGAC` | scale of the GGA (LYP) correlation |

All three are **independent free parameters**. The Slater (LSD) exchange weight is
`(1 − ACM_A)`, tied to `A` alone — there is **no `A+B=1` constraint** (B3LYP itself
is `0.20 / 0.72`). `ACM_B` is empirically the *stiffest* direction (it controls the
gradient correction that repairs LDA over-binding).

## Modes

| Mode | LLM role | Optimizer |
|------|----------|-----------|
| `hybrid` (default) | meta-controller: γ, simplex scale, restart, form selection, physical-validity gate | Nelder–Mead |
| `pure` | proposes each ACM triple directly (OPRO-style) | none — ablation |

Stopping is **target-free** (objective plateau *or* evaluation budget), following
the DFT+U Bayesian-optimization literature — the loop never stops on a known MAE
target.

## Phases

- **Phase 1 (smoke test):** 3-parameter ACM vs **SAE6**, a six-molecule
  atomization-energy set (H₂, N₂, CO, H₂O, CH₄, NH₃; CCCBDB geometries,
  NIST-JANAF references). Establishes the loop end-to-end (best MAE ≈ 1.86
  kcal/mol).
- **Phase 2 (main):** the agent selects a **functional form** ∈ `{GH, RSH, mGGA}`
  *and* tunes its continuous parameters, benchmarked on **G2RC** (the
  reaction-energy subset of GMTKN55, 25 reactions / 47 species, W2-F12 references).

### Functional forms (Phase 2)

| Form | Exchange / Correlation | Free params |
|------|------------------------|-------------|
| `GH`   | Becke88 + LYP (B3LYP family)        | `ACM_A, ACM_B, ACM_C` |
| `RSH`  | LRC-PBE + LYP (range-separated, ω)  | `ACM_A, ACM_B, ACM_C, omega` |
| `mGGA` | TPSS + TPSS (meta-GGA hybrid)       | `ACM_A, ACM_B, ACM_C` |

## Repository layout

```
config.py          paths, server, model, NM settings — edit here first
benchmark.py       SAE6 geometries + reference energies (Phase 1)
gmtkn55_g2rc.py    G2RC species, reactions, W2-F12 references (Phase 2)
functionals.py     FunctionalForm abstraction + %method renderers (GH/RSH/mGGA)
orca_runner.py     SSH -> kubectl exec -> ORCA in pod -> parse stdout
evaluator.py       SAE6 MAE for one ACM set
g2rc_evaluator.py  G2RC reaction-energy MAE for one (form, params)
optimizer.py       Nelder–Mead with agent-controllable γ
agent.py           decide_meta() meta-controller + propose() pure ablation
utils.py           parsing / validation / projection helpers
main.py            hybrid outer loop (--mode hybrid|pure)
test_smoke.py      SSH / ORCA / agent connectivity checks
slides/            weekly progress deck (Markdown -> PPTX via build_slides.py)
```

## Requirements

- Python 3.11 (`pip install openai python-dotenv numpy`)
- **ORCA 6.1.1** — runs in a remote Kubernetes pod (CPU, serial); not bundled.
- A local LLM endpoint — this project uses **qwen2.5-3b** served by
  [Ollama](https://ollama.com/) over an OpenAI-compatible API.

## Configuration

Settings are read from the environment (see `config.py`), loaded from `.env` and
then `.env.lab` (which overrides). **These files are git-ignored — they hold
secrets and are never committed.** Copy the template to start:

```bash
cp .env.example .env       # then fill in your values
```

Key variables: `OPENAI_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` (point at your local
LLM), and the lab/pod overrides (`LAB_SSH_HOST`, `ORCA_POD`, `ORCA_NS`, `PLINK`).

## Running

```bash
python test_smoke.py    # verify SSH / ORCA / agent before a full run (exit 0 = OK)
python main.py          # run the optimization loop (--mode hybrid|pure)
```

Logs go to stdout and a run-log JSON in the working directory.

## Status

- Phase 1 (SAE6) loop validated end-to-end; best MAE ≈ 1.86 kcal/mol. A
  parameter-sensitivity study confirmed all three ACM parameters are genuine
  degrees of freedom (`ACM_B` is the stiffest).
- Phase 2 scaffolding in place and pod-validated (GH at B3LYP defaults →
  G2RC MAE ≈ 4.98 kcal/mol, matching literature). Agent functional-form
  selection is the next milestone.

## Notes

ORCA executes remotely; the driver runs on Windows and submits jobs into a Linux
pod. `CLAUDE.md` holds the detailed operational notes (pod setup, resource limits,
OS-boundary gotchas).
