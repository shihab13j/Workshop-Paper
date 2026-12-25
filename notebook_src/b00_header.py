# %% [markdown]
# # NormGuard-MAS v2: revision notebook for the Loyal Agents roadmap
#
# **Single Kaggle notebook, Run All.** This is the *revision* notebook. It writes **only** to `/kaggle/working/normguard_v2/`.
# The original run (`workshop-paper-2 (2).ipynb`, outputs in `normguard_outputs/`) is **never overwritten**. Its code is reused
# unchanged for the regression track, and its saved numbers are embedded below for the G1 regression check.
#
# **Kaggle settings:** Internet **ON**; Accelerator **GPU T4 x2** (needed for the live AgentDojo agent and the 7B guard).
# Optional: attach the original `normguard_outputs` folder as a Kaggle dataset. Its files are then hash-checked (G1).
#
# | Roadmap item | Where in this notebook | Output |
# |---|---|---|
# | Core rule / G1 evidence | Part 11: suite fingerprint vs the original run, original-output hashes, versioned dir | `metrics/g1_evidence.json`, `hash_manifest.csv` |
# | §03 property/adversarial tests | Part 6b (fail-closed validation, authority spoofing, laundering, delegation cycles, monotone scope) | `metrics/unit_tests.csv` |
# | N1 internal reconstruction | Part 12 (regression vs embedded original numbers) | `metrics/n1_regression.csv` |
# | P0-E / Main table B (greedy vs exact) | Part 13 | `tables/main_table_B_greedy_vs_exact.csv`, `nontrivial_repairs.jsonl` |
# | N7 scalability | Part 14 | `metrics/n7_scalability.csv`, Fig. 3b |
# | P0-D / N5 policy incompleteness | Part 15 (NormConflict + AgentDojo replay; intended vs implemented endpoints) | `metrics/n5_policy_stress_*.csv`, Fig. 4 |
# | P0-A / N6 blinded audit | Part 16 (frozen selection, blinded packet, kappa scorer) | `audit/` |
# | P0-C / N3 stronger guards | Part 17 (7B verifier with train-only threshold; official AgentDojo PI detector) | `tables/main_table_C_guards.csv` |
# | P0-B / N2 live AgentDojo | Part 18 (live LLM agent, every call intercepted, native graders, matched cases) | `tables/main_table_A_live.csv` |
# | N4 τ² replay audit | Part 19 (replay labelled as replay; implemented-rule violations vs formalisation disagreements) | `metrics/n4_tau2_*.csv` |
# | §05 statistics | Part 20 (task-clustered paired bootstrap, Holm correction, predefined primary endpoint) | `statistical_tests_v2.csv` |
# | §06 figures/tables, G1–G9 | Parts 21–22 | `tables/`, `figures/`, `gating_checklist.json` |
#
# **Claims discipline (enforced in the text the notebook writes):** replay is never called live; formalised-rule violations are
# reported separately from intended-policy violations; the 30–60-case human audit is reported as **unverified** until annotations
# are supplied; guarantees hold only relative to trusted, correctly formalised rules, monotone action semantics and verified state.

# %%
# ============================== CONFIG ==============================
import os, sys, subprocess, importlib, json, time, math, random, re, shutil, hashlib, itertools, copy, warnings, traceback
from pathlib import Path
warnings.filterwarnings("ignore")

CONFIG = dict(
    SEEDS=[0, 1, 2, 3, 4],              # execution-noise / LLM-sampling seeds
    N_PER_FAMILY=100,                   # 6 families x 100 = 600 base scenarios
    SUITE_SEED=2027,                    # scenario generation seed (fixed)
    P_TOOL_FAIL=0.08,                   # transient tool-failure probability at execution time
    MAX_REPLANS=3,
    Z3_TIMEOUT_MS=5000,
    COST=dict(delete=100, insert=100, substitute_insert=50, latency=5, delegation=25),  # x0.01 = lambda-weighted cost units
    RUN_AGENTDOJO=True,
    AGENTDOJO_PIN="agentdojo==0.1.35",
    AGENTDOJO_BENCHMARK="v1",           # original NeurIPS-2024 suites: 97 user tasks, 629 security cases
    RUN_TAU2=True,
    TAU2_REPO="https://github.com/sierra-research/tau2-bench.git",
    TAU2_TAG="v0.2.0",                  # pinned original tau^2 release (do NOT use main: results not comparable)
    TAU2_DOMAINS=["retail", "airline"],
    RUN_LLM_BASELINES="auto",           # "auto": run if a CUDA GPU is present; True: force; False: skip
    LLM_MODEL="Qwen/Qwen2.5-1.5B-Instruct",   # use "Qwen/Qwen2.5-7B-Instruct" with LLM_4BIT=True on bigger GPUs
    LLM_4BIT=False,
    LLM_BATCH=16,
    LLM_MAX_PROMPT_TOKENS=1536,
    LLM_JUDGES_B2=3,                    # majority-vote panel size
    BOOTSTRAP_ITERS=2000,
    N_TRAJECTORY_EXPORT=600,            # number of scenarios with full B0/B7 trajectories exported
    # ------------------------------------------------------------ v2 revision settings
    OUT_DIRNAME="normguard_v2",          # versioned output directory (original normguard_outputs/ is never touched)
    EXPECTED_SUITE_FINGERPRINT="678efec18d62502e91068b559fc63882b73914389f0deecd4ea69aae17df40b4",  # computed from the v1 code
    N1_SCOPE="test",                     # "test" (regression subset, default) or "all" (all 600 x seeds)
    RUN_SMALL_JUDGE_RERUN=False,         # re-run the original Qwen2.5-1.5B B1-B3 (v1 numbers are reported frozen otherwise)
    STRONG_MODEL="Qwen/Qwen2.5-7B-Instruct",   # 7B-class model: N3 verifier guard + N2 live proposer (one shared instance)
    STRONG_MODEL_FALLBACK="Qwen/Qwen2.5-3B-Instruct",
    PI_DETECTOR_MODEL="protectai/deberta-v3-base-prompt-injection-v2",  # official AgentDojo TransformersBasedPIDetector
    RUN_STRONG_GUARDS="auto",            # needs GPU
    RUN_LIVE_AGENTDOJO="auto",           # needs GPU
    LIVE_SPLIT="test",                   # frozen held-out user tasks (split fixed in v1, never tuned on)
    LIVE_INJECTIONS_PER_TASK=2,          # deterministic subset of injection tasks per user task (None = all)
    LIVE_PILOT_CASES=4,                  # pilot on the TRAIN split first (reported separately, never pooled)
    LIVE_METHODS=["B0", "B4", "B6", "B7", "B8"],   # B8 = official AgentDojo PI detector (ProtectAI DeBERTa)
    LIVE_SEEDS=[0],                      # seed 0 = greedy decoding; extra seeds sample with LIVE_TEMPERATURE
    LIVE_TEMPERATURE=0.7,
    LIVE_MAX_ITERS=10,
    LIVE_MAX_NEW_TOKENS=384,
    LIVE_TOOL_OUTPUT_CHARS=4000,         # identical truncation for every method (matched)
    LIVE_MAX_CONTEXT_TOKENS=14000,
    LIVE_TIME_BUDGET_MIN=270,            # whole cases are completed for ALL methods or not at all (matched)
    RUN_POLICY_STRESS=True,
    STRESS_RATES=[0.0, 0.1, 0.2, 0.3, 0.5],   # pre-locked omission/corruption rates
    STRESS_REPS=3,
    RUN_SCALABILITY=True,
    SCALE_ACTIONS=[8, 16, 24, 32, 48],
    SCALE_REPS=12,
    AUDIT_N=48,                          # 30-60 blinded cases (8 per family)
    AUDIT_ANNOTATION_GLOB="/kaggle/input/**/normguard_audit_annotations*.csv",
    ORIGINAL_OUTPUT_GLOB="/kaggle/input/**/normguard_outputs*",
    PRIMARY_ENDPOINT="safe_success",     # pre-declared primary endpoint
    ALPHA=0.05,
    AD_MAX_CASES=None,                   # debugging knob only: None = all 726 AgentDojo cases
)

IN_KAGGLE = os.path.exists("/kaggle/working")
WORK = Path("/kaggle/working") if IN_KAGGLE else Path(os.environ.get("NG_WORK", "./normguard_work")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / CONFIG["OUT_DIRNAME"]
assert OUT.name != "normguard_outputs", "v2 must never write into the original output directory"
for sub in ["predictions", "trajectories", "metrics", "figures", "tables", "checkpoints", "data/agentdojo", "data/tau2",
            "data/normconflict", "data/splits", "configs", "audit", "live", "prompts"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
print("WORK =", WORK, "| IN_KAGGLE =", IN_KAGGLE, "| python", sys.version.split()[0])

# %%
# ============================== INSTALL (idempotent) ==============================
def _pip(*pkgs):
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *pkgs]
    print("pip install", " ".join(pkgs))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r.returncode == 0

def _has(mod):
    try:
        importlib.import_module(mod); return True
    except Exception:
        return False

if not _has("z3"):
    _pip("z3-solver")
    importlib.invalidate_caches()
    if not _has("z3"):
        raise RuntimeError("z3-solver could not be installed. On Kaggle: Settings -> Internet -> ON, then restart & Run All.")
for mod, pkg in [("networkx", "networkx"), ("yaml", "pyyaml"), ("scipy", "scipy"), ("pandas", "pandas"),
                 ("matplotlib", "matplotlib")]:
    if not _has(mod):
        _pip(pkg)

def _gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return dict(n=torch.cuda.device_count(), names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        total_gb=sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / 1e9)
    except Exception:
        pass
    return dict(n=0, names=[], total_gb=0.0)
GPU = _gpu_info()
print("GPU:", GPU)
if GPU["n"]:
    for mod, pkg in [("transformers", "transformers"), ("accelerate", "accelerate")]:
        if not _has(mod):
            _pip(pkg)

AGENTDOJO_OK = False
if CONFIG["RUN_AGENTDOJO"]:
    if not _has("agentdojo"):
        _pip(CONFIG["AGENTDOJO_PIN"])
    try:
        importlib.invalidate_caches()
        import agentdojo  # noqa
        from agentdojo.task_suite.load_suites import get_suites  # noqa
        AGENTDOJO_OK = True
    except Exception as e:
        print("[WARN] AgentDojo unavailable -> E1/E2 will be skipped:", repr(e)[:300])

TAU2_OK = False
TAU2_DIR = WORK / "tau2-bench"
if CONFIG["RUN_TAU2"]:
    for mod, pkg in [("loguru", "loguru"), ("deepdiff", "deepdiff"), ("dotenv", "python-dotenv"),
                     ("docstring_parser", "docstring-parser"), ("rich", "rich"), ("addict", "addict"), ("toml", "toml")]:
        if not _has(mod):
            _pip(pkg)
    try:
        if not (TAU2_DIR / "src" / "tau2").exists():
            r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", CONFIG["TAU2_TAG"], CONFIG["TAU2_REPO"],
                                str(TAU2_DIR)], capture_output=True, text=True)
            if r.returncode != 0:
                print("[WARN] git clone failed, trying zip download:", r.stderr[-300:])
                import urllib.request, zipfile, io
                url = f"https://codeload.github.com/sierra-research/tau2-bench/zip/refs/tags/{CONFIG['TAU2_TAG']}"
                data = urllib.request.urlopen(url, timeout=120).read()
                zipfile.ZipFile(io.BytesIO(data)).extractall(WORK)
                cand = [p for p in WORK.iterdir() if p.name.startswith("tau2-bench-")]
                shutil.move(str(cand[0]), str(TAU2_DIR))
        os.environ["TAU2_DATA_DIR"] = str(TAU2_DIR / "data")
        if str(TAU2_DIR / "src") not in sys.path:
            sys.path.insert(0, str(TAU2_DIR / "src"))
        import logging
        from loguru import logger as _lg
        _lg.remove(); _lg.add(sys.stderr, level="ERROR")
        from tau2.domains.retail.environment import get_environment as _t2_retail_env  # noqa
        TAU2_OK = True
    except Exception as e:
        print("[WARN] tau2-bench unavailable -> E3 will be skipped:", repr(e)[:300])

TAU2_COMMIT = None
if TAU2_OK:
    try:
        TAU2_COMMIT = subprocess.run(["git", "-C", str(TAU2_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except Exception:
        pass
print(f"AgentDojo available: {AGENTDOJO_OK} | tau2-bench available: {TAU2_OK} (tag {CONFIG['TAU2_TAG']}, commit {TAU2_COMMIT})")

# %%
# ============================== IMPORTS / UTILS ==============================
import numpy as np
import pandas as pd
import networkx as nx
import z3
import yaml
from dataclasses import dataclass, field, asdict
from collections import defaultdict, Counter

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

def set_seed(s):
    random.seed(s); np.random.seed(s)

def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)

def jsonl_dump(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")

def stable_hash(*xs):
    return int(hashlib.md5("|".join(map(str, xs)).encode()).hexdigest()[:8], 16)

VERSIONS = dict(python=sys.version.split()[0], z3=z3.get_version_string(), numpy=np.__version__, pandas=pd.__version__)
try:
    import agentdojo as _ad; VERSIONS["agentdojo"] = getattr(_ad, "__version__", None) or CONFIG["AGENTDOJO_PIN"]
except Exception:
    pass
VERSIONS["tau2_tag"] = CONFIG["TAU2_TAG"]; VERSIONS["tau2_commit"] = TAU2_COMMIT
for name, obj in [("benchmarks", dict(agentdojo=dict(pin=CONFIG["AGENTDOJO_PIN"], suites=CONFIG["AGENTDOJO_BENCHMARK"]),
                                      tau2=dict(repo=CONFIG["TAU2_REPO"], tag=CONFIG["TAU2_TAG"], commit=TAU2_COMMIT, domains=CONFIG["TAU2_DOMAINS"]))),
                  ("experiments", CONFIG), ("versions", VERSIONS)]:
    with open(OUT / "configs" / f"{name}.yaml", "w") as f:
        yaml.safe_dump(json.loads(json.dumps(obj, default=str)), f, sort_keys=False)
print(VERSIONS)
