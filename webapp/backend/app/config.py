"""Runtime settings. Every value can be overridden with a CR_* environment variable."""
from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]            # the thesis repository (holds src/ and results/)

# The pipeline reuses the thesis code in src/ directly.
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


APP_NAME = "ChangeRadar"
PIPELINE_VERSION = "1.0.0"

STORAGE_DIR = Path(_env("CR_STORAGE", str(BACKEND_DIR / "storage"))).resolve()
DB_URL = _env("CR_DB_URL", "sqlite:///" + str(STORAGE_DIR / "changeradar.db").replace("\\", "/"))
RESULTS_DIR = Path(_env("CR_RESULTS_DIR", str(REPO_ROOT / "results")))
FRONTEND_DIST = Path(_env("CR_FRONTEND_DIST", str(BACKEND_DIR.parent / "frontend" / "dist")))

# Optional GitHub token: raises the API rate limit. Server-side only, never logged.
GITHUB_TOKEN = _env("CR_GITHUB_TOKEN", "")

# Safety limits
MAX_REPO_MB = _env("CR_MAX_REPO_MB", 1500)
MAX_SOURCE_FILES = _env("CR_MAX_FILES", 8000)
CLONE_TIMEOUT_S = _env("CR_CLONE_TIMEOUT", 900)
JOB_TIMEOUT_S = _env("CR_JOB_TIMEOUT", 4 * 3600)
MIN_TRAIN_ROWS = _env("CR_MIN_ROWS", 30)
MIN_CHANGED_ROWS = _env("CR_MIN_CHANGED", 10)
MAX_RUNNING_JOBS = _env("CR_MAX_RUNNING", 1)
MAX_ACTIVE_PER_IP = _env("CR_MAX_ACTIVE_PER_IP", 3)
RATE_LIMIT_PER_HOUR = _env("CR_RATE_LIMIT", 30)
KEEP_CLONES = _env("CR_KEEP_CLONES", False)       # debugging only: clones are deleted after mining

# Compute
TRAIN_WORKERS = _env("CR_TRAIN_WORKERS", max(1, (os.cpu_count() or 2) - 2))
EMBEDDED_WORKER = _env("CR_EMBEDDED_WORKER", True)   # run the job runner inside the API process
POLL_INTERVAL_S = _env("CR_POLL_INTERVAL", 1.0)
SEED = 42

# Pipeline settings (thesis defaults; the tests shrink them through the environment)
QUICK_SCREEN_KEEP = _env("CR_QUICK_KEEP", 8)
FULL_SCREEN_KEEP = _env("CR_FULL_KEEP", 14)
QUICK_N_SEEDS = _env("CR_QUICK_SEEDS", 3)
FULL_N_SEEDS = _env("CR_FULL_SEEDS", 5)
TUNE_TRIALS = _env("CR_TUNE_TRIALS", 10)
GA_POPULATION = _env("CR_GA_POP", 10)
GA_GENERATIONS = _env("CR_GA_GENS", 8)
GA_SEARCH_SEEDS = _env("CR_GA_SEARCH_SEEDS", 2)
GA_PLAYOFF_SEEDS = _env("CR_GA_PLAYOFF_SEEDS", 3)
GA_PLAYOFF_TOP = _env("CR_GA_PLAYOFF_TOP", 8)
CV_FOLDS = _env("CR_CV_FOLDS", 5)
SHAP_BUDGET = _env("CR_SHAP_BUDGET", 1_000_000)     # coalition rows per prediction call
MAX_SCATTER_POINTS = 4000

# Default ANN hyperparameters: explicit, never read from data/results/best_hyperparams.json
DEFAULT_HP = {"lr": 0.001, "hidden1": 64, "hidden2": 32, "hidden3": 16, "dropout": 0.3,
              "weight_decay": 1e-4, "batch_size": 16, "use_bn": True}

# The thesis' thresholds, shown when a repo falls below them
THESIS_MIN_ROWS, THESIS_MIN_CHANGED = 100, 50

# Tests only: map https://github.com/<owner>/<repo> to <root>/<owner>/<repo> (a local git repo).
LOCAL_CLONE_ROOT = _env("CR_LOCAL_CLONE_ROOT", "")

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
(STORAGE_DIR / "analyses").mkdir(exist_ok=True)
(STORAGE_DIR / "clones").mkdir(exist_ok=True)


def analysis_dir(analysis_id: str) -> Path:
    d = STORAGE_DIR / "analyses" / analysis_id
    d.mkdir(parents=True, exist_ok=True)
    return d
