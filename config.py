import os
from pathlib import Path
from dotenv import load_dotenv

# Load shared keys (.env) then lab-specific overrides (.env.lab).
# Either file can be overridden via ENV_FILE / ENV_FILE_LAB env vars.
_HERE = Path(__file__).parent   # D:\brick\D\20260421\Agentic_RL\working\orca_acm
load_dotenv(os.environ.get("ENV_FILE",     str(_HERE / ".env")))
load_dotenv(os.environ.get("ENV_FILE_LAB", str(_HERE / ".env.lab")), override=True)

# --- Lab compute pod (ORCA via plink -> kubectl exec) -----------------------
# ORCA runs in pod `zhang-orca` on node v00; binaries staged on a v00 hostPath.
# Connection: plink + Pageant (key qclab_zhang) -> qcl -> kubectl exec into pod.
PLINK         = os.getenv("PLINK", r"C:\Program Files\PuTTY\plink.exe")
LAB_SSH_HOST  = os.getenv("LAB_SSH_HOST", "zhang@130.54.50.100")
ORCA_POD      = os.getenv("ORCA_POD", "zhang-orca")
ORCA_NS       = os.getenv("ORCA_NS", "ns-general")
ORCA_DIR      = "/data/orca/orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg"
ORCA_BIN      = ORCA_DIR + "/orca"
ORCA_SCRATCH  = "/data/scratch"
# Concurrent ORCA jobs in the pod. The pod is CPU-capped at 8 cores (cgroup
# cpu.max), but `nproc` inside reports 36 (whole v00 node) — ORCA's BLAS/OpenMP
# would auto-detect 36 and oversubscribe. We parallelize ACROSS jobs, not within:
# run MAX_CONCURRENT_JOBS serial jobs, each pinned to ORCA_THREADS thread(s).
# Keep MAX_CONCURRENT_JOBS * ORCA_THREADS <= 8 to stay inside the cap.
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "6"))
ORCA_THREADS        = int(os.getenv("ORCA_THREADS", "1"))  # BLAS/OMP threads/job

# --- Local paths ------------------------------------------------------------
LOCAL_WORK_DIR = Path(r"D:\brick\D\20260421\Agentic_RL\working\orca_acm\runs")
LOG_FILE       = Path(r"D:\brick\D\20260421\Agentic_RL\working\orca_acm\run_log.json")

# --- DFT settings -----------------------------------------------------------
BASIS   = "def2-TZVP"
NPROCS  = 1   # serial ORCA (pod has no MPI binaries); parallelism is across jobs

# --- Starting parameters (B3LYP defaults) -----------------------------------
INIT_PARAMS = {"ACM_A": 0.20, "ACM_B": 0.72, "ACM_C": 0.81}

# --- Agent ------------------------------------------------------------------
LLM_MODEL       = os.getenv("LLM_MODEL", "gpt-5.2")
LLM_BASE_URL    = os.getenv("LLM_BASE_URL", "").strip() or None
MAX_ITERATIONS  = 20      # used by pure-agent mode
CONVERGENCE_MAE = 2.0     # kcal/mol

# --- Hybrid NM-agent loop ---------------------------------------------------
# Phase 1: ACM only (3 parameters)
PARAM_NAMES       = ["ACM_A", "ACM_B", "ACM_C"]
# Phase 2 placeholder: uncomment to add ω (requires RSH functional in ORCA)
# PARAM_NAMES     = ["ACM_A", "ACM_B", "ACM_C", "omega"]
# INIT_PARAMS["omega"] = 0.30  # bohr^-1, starting point for ω tuning

NM_STEPS_PER_ROUND = 15    # NM iterations per outer agent decision
NM_MAX_ROUNDS      = 8     # outer loop bound (agent decides meta each round)
NM_FATOL           = 0.05  # NM convergence tolerance (kcal/mol function spread)

# --- Target-free stopping criterion (Yu et al., npj Comput Mater 2020) -------
# Real runs do NOT know the ground-truth MAE, so we cannot stop on "MAE <= target".
# Instead we mirror the literature: stop on an OBJECTIVE PLATEAU *or* a BUDGET cap.
#   plateau  : |Δ(best MAE)| < OUTER_FTOL for OUTER_PATIENCE consecutive rounds
#   budget   : cumulative ORCA evaluations across all rounds >= MAX_ORCA_EVALS
# CONVERGENCE_MAE is kept only as a logged annotation ("target_reached"), never
# as the terminator.
OUTER_FTOL     = float(os.getenv("OUTER_FTOL", "0.05"))   # kcal/mol; round-to-round Δbest
OUTER_PATIENCE = int(os.getenv("OUTER_PATIENCE", "2"))    # consecutive flat rounds to stop
MAX_ORCA_EVALS = int(os.getenv("MAX_ORCA_EVALS", "400"))  # cumulative SP-eval budget

# Agent double-check: when a plateau is detected, optionally let the LLM confirm
# it is genuine convergence — or veto the stop and force a restart from the best
# point to try to escape a suspected local minimum. The budget cap is NOT
# double-checked (it's a hard resource limit on a shared node). Bounded by
# AGENT_DOUBLE_CHECK_MAX vetoes so the loop can't run forever.
AGENT_DOUBLE_CHECK     = os.getenv("AGENT_DOUBLE_CHECK", "0").lower() in ("1", "true", "yes", "on")
AGENT_DOUBLE_CHECK_MAX = int(os.getenv("AGENT_DOUBLE_CHECK_MAX", "2"))

# Explore-then-refine: NM contracts the simplex automatically within a round, so
# we never reduce simplex_scale to *refine* mid-round. simplex_scale only matters
# at a RESTART. Policy on a plateau: first ESCAPE with a LARGER simplex (try to
# jump to a better basin); after N_ESCAPE_ATTEMPTS escapes fail to improve the
# best, REFINE with a SMALL simplex to pin the minimum, then accept convergence.
N_ESCAPE_ATTEMPTS = int(os.getenv("N_ESCAPE_ATTEMPTS", "2"))

# An escape must RELOCATE the search, not inflate the simplex in place. NM is a
# descent method that always keeps its best vertex, so anchoring the simplex on
# the incumbent minimum (sim[0] = best) makes it contract straight back — a
# larger scale only adds far vertices NM rejects. Instead we read the agent's
# escalating simplex_scale as a JUMP DISTANCE: displace the center away from the
# incumbent by that much, then build a NORMAL small simplex (ESCAPE_LOCAL_SCALE)
# at the new site so NM does a fresh local descent in a different basin. The
# global best is tracked separately, so a jump into a worse basin loses nothing.
ESCAPE_LOCAL_SCALE = float(os.getenv("ESCAPE_LOCAL_SCALE", "0.12"))  # NM simplex at the relocated site
ESCAPE_SEED        = int(os.getenv("ESCAPE_SEED", "20260602"))       # reproducible escape jumps
# refine_pin pins the minimum with a deliberately SMALL simplex. A small model
# won't shrink the scale on its own, so this is forced programmatically.
REFINE_PIN_SCALE   = float(os.getenv("REFINE_PIN_SCALE", "0.06"))
