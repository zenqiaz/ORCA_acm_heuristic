# CLAUDE.md — ACM Parameter Optimization: Hybrid Agent + Nelder-Mead

## Architecture

**Hybrid LLM-classical optimization**: a local LLM acts as meta-controller for
Nelder-Mead, deciding simplex reflection coefficient γ, simplex scale, and
restart strategy each outer round. NM handles continuous parameter search within
each round. The LLM's cost is negligible relative to ORCA SP calculations.

Two operational modes (selectable via `--mode`):

| Mode | Agent role | Optimizer | Use |
|------|-----------|-----------|-----|
| `hybrid` (default) | Meta-controller: decides γ, scale, restart, physical validation | Nelder-Mead (NM_STEPS_PER_ROUND steps/round) | Main contribution |
| `pure` | Proposes each ACM triple directly (OPRO-style) | None | Ablation condition (c) |

**Experimental phases:**
- Phase 1 (smoke test): ACM 3-param `[ACM_A, ACM_B, ACM_C]`, SAE6 benchmark
- Phase 2 (main, placeholder): ACM + ω 4-param, adds functional-form selection

## Project goal

Validate the hybrid meta-controller architecture on the ACM/SAE6 smoke test,
then extend to GMTKN55 subsets and Phase 2 (ACM + ω range-separated hybrids)
where the agent's categorical decisions (functional form selection) are
irreplaceable by numerical optimizers alone.

## ACM parameters (action space)

Per ORCA manual 3.4.4 (eq 3.5):
`E_XC = a·E_X^HF + (1−a)·E_X^LSD + b·E_X^GGA + E_C^LSD + c·E_C^GGA`,
with `a=ScalHFX=ACM_A`, `b=ScalDFX=ACM_B`, `c=ScalGGAC=ACM_C`.

| Parameter | Meaning | Typical range |
|-----------|---------|---------------|
| `ACM_A`   | Fraction of exact (HF) exchange | 0.10 – 0.35 |
| `ACM_B`   | Scale of the **GGA exchange gradient correction** | 0.60 – 0.90 |
| `ACM_C`   | Scale of the GGA (LYP) correlation | 0.70 – 1.00 |

All three are **independent free parameters** (3-D for GH/mGGA; +`omega` → 4-D
for RSH). The **Slater (LSD) exchange coefficient is `(1 − ACM_A)`**, tied to A
*alone*; `ACM_B` independently scales the exchange gradient correction. **ORCA
imposes NO `A+B=1` or `A+B≤1` constraint** — B3LYP itself is `A=0.20, B=0.72`.
(`utils.project_acm` does rescale when `A+B>1`, but that is a plausibility guard,
not an ORCA requirement.)

B3LYP defaults: `ACM_A=0.20, ACM_B=0.72, ACM_C=0.81` — used as starting point.

> Correction (2026-06-04): an earlier "reduce to (A,C), derive `B=1−A`" change was
> reverted — it rested on a misreading of 3.4.4 (treating `1−A−B` as a Slater-LDA
> remainder). `ACM_B` is a genuinely independent DOF. B's actual sensitivity is
> assessed by a B-only scan (`scan_b_sensitivity.py`), not an `A+B=1` collapse.

## Benchmark (SAE6)

Six small closed-shell molecules: H₂, N₂, CO, H₂O, CH₄, NH₃.
Reward signal: mean absolute error (MAE) of atomization energies vs.
experimental 0 K references (kcal/mol, NIST/JANAF).
Convergence target: MAE < 2.0 kcal/mol.

Geometry source: experimental equilibrium structures (NIST CCCBDB).
Atom reference states: ground-state spin multiplicities (H=2, C=3, N=4, O=3).

## Stopping criterion (target-free)

Real optimization runs do **not** know the ground-truth MAE, so the loop must not
stop on `MAE <= CONVERGENCE_MAE`. We follow the DFT+U BO literature (Yu et al.,
*npj Comput Mater* 2020), which stops on an **objective plateau OR an iteration
budget** — never on a known target. `CONVERGENCE_MAE` (2.0) survives only as a
logged annotation (`target_reached`), never as the terminator.

| Mode | Plateau | Budget | Other terminators |
|------|---------|--------|-------------------|
| `hybrid` | explore-then-refine ladder exhausted: `rounds_since_improve >= max(OUTER_PATIENCE, N_ESCAPE_ATTEMPTS+2)` → `status=plateau` (or `plateau_confirmed` via double-check) | cumulative ORCA evals ≥ `MAX_ORCA_EVALS` → `status=budget_exhausted` | `NM_MAX_ROUNDS` rounds → `max_rounds` |
| `pure` | no `>OUTER_FTOL` improvement for `PURE_STAGNATION_PATIENCE` iters → `plateau` | `MAX_ITERATIONS` iters → `max_iterations` | agent `converged=true` → `agent_converged`; ORCA error → `orca_error` |

**Improvement is measured on the GLOBAL best** (monotone non-increasing): each
round's `gain = prev_best − new_best ≥ 0`; a round with `gain < OUTER_FTOL`
(including a worse round, which gains 0) counts as no-improvement and advances
`rounds_since_improve`. This is the Δf-plateau of Yu et al. applied to the running
objective. (Do NOT key it on `abs(prev − this_round_NM_best)`: a bad exploratory
round would then falsely reset the counter.) The plateau STOP fires only after the
explore-then-refine ladder (below) has run, not on the first flat round.

**Explore-then-refine ladder (the plateau driver):** NM contracts its simplex
automatically *within* a round, so we never shrink `simplex_scale` to refine
mid-round. On a plateau the loop walks a phase ladder keyed on
`rounds_since_improvement` (NOT on whether the agent set `restart=True` — a small
model may decline restart yet still escalate scale, which is an escape in practice):
`refine_local` (rsi 0) → `escape` (1..`N_ESCAPE_ATTEMPTS`, escalate scale to jump
basins) → `refine_pin` (rsi > budget, small scale to pin the minimum) → stop. The
plateau triggers when `rounds_since_improve >= max(patience, N_ESCAPE_ATTEMPTS+2)`,
so the whole ladder runs before stopping. The agent receives the phase fields
(`rounds_since_improvement`, `escape_budget`, `last_simplex_scale`) and is told the
policy. CAVEAT (qwen2.5-3b): it reliably does the *escalate/escape* branch with
good reasoning but does NOT execute the *refine_pin shrink* branch — it only knows
"explore harder." Harmless on SAE6 (1.86 is the floor; NM self-pins each round),
but a guaranteed refine needs a programmatic scale override on the refine_pin phase,
or a larger model. A real escape-from-local-minimum test needs a system with
genuine multiple minima (Phase 2 +ω, or a GMTKN55 subset) — SAE6/3-param has none.

**Agent double-check (`--agent-double-check`, opt-in)**: when the ladder is
exhausted, `agent.confirm_convergence()` audits the stop — either accept (`status=
plateau_confirmed`) or **veto** it, which resets the ladder and forces a fresh
escape restart. Vetoes are bounded by `AGENT_DOUBLE_CHECK_MAX` (default 2); past
that the plateau stops, and `confirm_convergence` hard-forces `converged=true` when
`override_budget_left` hits 0. **The budget cap is never double-checked** — it is a
hard resource limit on a shared node. Each veto writes a `double_check` log record.

Knobs (config.py, all env-overridable; hybrid also via CLI
`--ftol/--patience/--budget/--agent-double-check/--double-check-max`):
`OUTER_FTOL=0.05`, `OUTER_PATIENCE=2`, `MAX_ORCA_EVALS=400`,
`AGENT_DOUBLE_CHECK=0`, `AGENT_DOUBLE_CHECK_MAX=2`.
Note the unit difference: hybrid patience is in **rounds** (~`NM_STEPS_PER_ROUND`
evals each); pure patience (`PURE_STAGNATION_PATIENCE=5`, main.py) is in **iterations**
(1 eval each). Final best is still passed once through the agent's physical-validity
gate, but only as a logged `final_validation` annotation — it no longer gates exit.

## File map

```
orca_acm/
├── CLAUDE.md          # this file
├── config.py          # paths, server, model, NM settings — edit here first
├── benchmark.py       # SAE6 molecule geometries and reference energies
├── orca_runner.py     # plink → kubectl exec → ORCA in pod → parse stdout (energy/dipole/gap)
├── evaluator.py       # computes per-molecule AE and MAE for one ACM set
├── optimizer.py       # custom Nelder-Mead with agent-controllable γ
├── agent.py           # decide_meta() + propose() (pure-agent ablation)
├── utils.py           # parse_json_only, validate_proposal, validate_meta_decision,
│                      # project_acm, extract_total_energy
├── test_smoke.py      # sanity checks: SSH / ORCA binary / SP calc / agent API
├── main.py            # hybrid outer loop (--mode hybrid|pure)
├── .env               # OPENAI_API_KEY and shared settings
└── .env.lab           # lab-server overrides (loaded after .env, takes priority)
```

## Lab compute pod (ORCA via direct-exec)

ORCA runs in a Kubernetes pod on the lab cluster; calculations are submitted from
the local Windows machine via `plink` + Pageant (key `qclab_zhang`) → `qcl` →
`kubectl exec` into the pod. No MCP, no OPI — `orca_runner.run_orca` pipes a bash
script to `kubectl exec -i ... -- bash -s`, runs ORCA in a per-job scratch dir, and
parses the captured output locally.

| Setting | Value |
|---------|-------|
| SSH host | `zhang@130.54.50.100` (`qcl`, control-plane) |
| Pod / ns | `zhang-orca` / `ns-general` (scheduled on GPU-less-request → node `v00`) |
| ORCA binary | `/data/orca/orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg/orca` |
| ORCA store | hostPath `/data/zhang/orca` on `v00` (staged once, persists) |
| Scratch | `/data/scratch/<label>` (emptyDir, cleaned per job) |

ORCA 6.1.1, serial only (`*_mpi*` binaries excluded — serial needs no OpenMPI).
Up to `MAX_CONCURRENT_JOBS` (default 6) jobs run concurrently in the pod.
Pod manifest: `orca-pod.yml`; recreate with `kubectl apply -f orca-pod.yml`.
The droplet (`root@188.166.232.163`) was only the ORCA parts-donor; nothing runs there.
Quoting gotcha: don't send `bash -c "..."` through plink (quotes mangle) — pipe a
script via stdin (`bash -s`) or use argv with no quotes.

## ⚠️ System differences: local (here) vs. lab pod (server)

The driver runs on **Windows**; ORCA runs in a **Linux pod**. Don't assume they match.

- **OS / shell**: local is Windows + PowerShell (`$null`, `$env:VAR`, `\` paths, `plink`);
  the pod is Ubuntu 24.04 + bash (`/dev/null`, `$VAR`, `/` paths). Remote scripts must be
  POSIX/bash and **LF-only** — CRLF or a UTF-8 BOM on a piped script breaks the shebang
  (strip with `sed -i '1s/^\xEF\xBB\xBF//;s/\r$//'`). Build paths for the pod with `/`,
  never `os.path.join` on Windows.
- **Per-session prerequisites that don't exist locally**: (1) Pageant must hold
  `qclab_zhang` (auto-loads at login via the Startup shortcut; relaunch after reboot if
  plink says "No supported authentication methods"); (2) the Ollama tunnel
  `127.0.0.1:11434 → zhang-ollama` must be re-created each session
  (`plink -ssh -batch -agent -L 11434:127.0.0.1:11434 zhang@130.54.50.100 "kubectl
  port-forward -n ns-general pod/zhang-ollama 11434:11434"`, **no `-N`**). Symptom if
  missing: agent calls fail "Connection error" to 127.0.0.1:11434.
- **Pod resource limits (cgroup), NOT visible via normal tools**:
  - **CPU capped at 8 cores, but `nproc` reports 36** (whole v00 node). You CANNOT make
    `nproc` report 8 from the manifest — `limits.cpu` is a CFS *quota*, not a CPU-count
    change (only admin-set static CPU Manager + Guaranteed QoS would, which we can't do).
    Instead we parallelize across jobs and **pin threads per job**: `orca_runner` exports
    `OMP/OPENBLAS/MKL_NUM_THREADS = ORCA_THREADS` (config, default 1) before running ORCA,
    so 6 concurrent serial jobs don't each spawn 36 BLAS threads. Keep
    `MAX_CONCURRENT_JOBS * ORCA_THREADS <= 8`. (Setting these in the pod `env:` is
    unreliable — `kubectl exec` doesn't inherit spec env; the run script is authoritative.)
  - **Memory capped at 16 GiB, no swap** → exceeding it is an instant OOM-kill, not a
    slowdown. Set `%maxcore` conservatively for larger systems.
  - **Scratch emptyDir capped at 20 GiB** on a shared, ~82%-full node disk → pod is
    *evicted* if exceeded. Runner cleans each job dir; don't leave large scratch behind.
  - **`restartPolicy: Never`**: an OOM/eviction/node-reboot does NOT auto-restart the pod
    — re-create with `kubectl apply -f orca-pod.yml`.
- **Numeric types crossing the boundary**: results parsed from ORCA + numpy in the
  optimizer can be numpy scalars (`np.float64`, `np.bool_`). `json.dumps` rejects
  `np.bool_`. `_write_log` has a numpy-coercing `default=`, and `optimizer` casts
  `stagnated` to native `bool` — keep new log fields native-typed too.
- **MPI / GPU**: pod has no MPI binaries (serial only) and requests no GPU. The
  `zhang-ollama` pod (LLM) is GPU; `zhang-orca` (ORCA) is CPU-only — different pods.
- **Egress**: the pod actually *can* reach the internet (tested `8.8.8.8:53` → OK), so it
  is not air-gapped. ORCA needs no callout, so this is informational only.

## Environment setup

```
# Install dependencies
pip install openai python-dotenv

# Set model via env var if needed (default: gpt-5.2)
# LLM_MODEL=gpt-4.1 python main.py
```

Both `.env` and `.env.lab` are loaded automatically by `config.py` at import.
Do not hardcode API keys — read them from environment only.

## How to run

```bash
# 1. Verify all components before the full run
python test_smoke.py        # exit 0 = all pass

# 2. Run the optimization loop
python main.py
```

Logs go to stdout and `smoke_test.log` / `run.log` in this directory.

## Agent output validation pipeline

**Hybrid mode (MetaDecision)**:
1. `parse_json_only(raw)` — strips fences / `<think>` blocks
2. `validate_meta_decision(raw, data)` — checks required keys, clamps γ to
   [0.1, 5.0], simplex_scale to [0.01, 2.0]; warnings for missing optional keys

**Pure-agent mode (ACM proposal)**:
1. `parse_json_only(raw)` — same
2. `validate_proposal(raw, data)` — checks ACM_A/B/C present, float-coercible, finite
3. `project_acm(arr)` — clamps to [0,1], rescales if ACM_A+ACM_B > 1.0

`ProposalError` is caught in `main.py`; loop retries up to MAX_PROPOSAL_RETRIES.

## Logging conventions

- Use `logging.getLogger(__name__)` in every module — never bare `print()`.
- `orca_runner` logs wall time as `total` elapsed, plus HOMO-LUMO gap when available.
- `agent` logs token usage as `prompt / completion / total` per call.
- `main.py` accumulates token totals and writes a JSON run log to `run_log.json`.

## Key design decisions

- **Utility functions live in `utils.py`**, not in the module that calls them.
  Validation, parsing, and coercion helpers all belong there.
- **Atom energies are cached per evaluation round** in `evaluator.py` — each
  element is computed once and reused across molecules.
- **`propose()` returns `(proposal, usage)`** so `main.py` can accumulate
  token costs across iterations without the agent needing global state.
- **`def2-TZVP`** (config `BASIS`) is used for all runs, including the smoke test's
  H₂O single point (small enough to stay fast).
- The runner in `orca_runner.py` is intentionally simple: direct `kubectl exec`,
  no MCP/OPI. Output is parsed locally (`utils.extract_total_energy` + dipole/gap
  regexes). If structured OPI output is ever needed, `server_with_product.py` (kept
  in this dir) could be staged into the pod with a Python 3.11 env.

## Related files (previous project)

Parsers and connection patterns were ported from:
- `D:/brick/D/20260217/working/server_helpers.py` → `extract_total_energy`
- `D:/brick/D/20260217/working/client_helpers.py` → `parse_json_only`
- `D:/brick/D/20260217/working/agent.py` → SSH/MCP connection pattern, token tracking
