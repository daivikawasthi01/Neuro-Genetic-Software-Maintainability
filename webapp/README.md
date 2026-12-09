# ChangeRadar

Paste a public GitHub URL; ChangeRadar learns from that repository's own history and
predicts which files will change most over the next 12 months, explains each prediction
with exact Shapley values, and shows how far to trust it (5-fold CV plus an out-of-time
backtest, always next to "last year's commit count"). It is the thesis method (GA feature
selection + ANN, `src/`) turned into a tool. There is no global model: every analysis trains
on the repository it analyses.

## Run it

Requirements: Python 3.12 with the thesis dependencies, Node 20+, git.

```powershell
pip install -r webapp/backend/requirements.txt     # once
python webapp/dev.py                                # API :8000 + Vite :5173 -> open http://localhost:5173
```

Single process (production-style), after building the frontend once:

```powershell
cd webapp/frontend; npm install; npm run build
cd ../backend;      python -m uvicorn app.main:app --port 8000   # serves the app and the API on :8000
```

Optional: set `CR_GITHUB_TOKEN` (environment only, never sent to the browser) to raise the
GitHub API rate limit used by the pre-flight check.

Docker (written, **not built or tested**): `cd webapp; docker compose up --build`.

Pre-compute the Home page's example gallery (heavy, clones real repositories; not run during
development): `cd webapp/backend; python -m scripts.seed_examples` (`--mode full`, `--only pydantic,mockito`).

## Tests

```powershell
cd webapp/backend;  python -m pytest -q        # unit tests + fixture-repo end-to-end (quick and full mode), ~4 min
cd webapp/frontend; npm test; npm run build
```

The backend end-to-end test builds a scripted git repository (60 Python files, 30 months of
backdated commits, via `git fast-import`) in a temp folder and runs the real job process on
it with tiny settings. No real repository and no heavy training.

## How it works

T = the HEAD commit date (or the last commit before an *as-of* date, Advanced options).

| Snapshot | Features at | Label | Used for |
|---|---|---|---|
| A | T − 12 m | commits in (T − 12 m, T] | training rows |
| Today | T | unknown | predictions |
| B | T − 24 m | commits in (T − 24 m, T − 12 m] | backtest training (scored on A's rows); only with ≥ 25 months of history |

- Mining reuses `src.data_collector.RepositoryHistoryIndex` and `src.language_adapters`
  (tree-sitter; code is parsed, never executed; the clone has no working tree and no hooks, and
  is deleted after mining). Files with `code_age_days == 0`, tests, docs, examples, vendored
  code, repo-root files and plain `.js` are not analysed.
- Preprocessing is `src/preprocess` split into fit (training rows) and apply: drop NaN, clip at
  the training 99th percentile, drop features with |r| > 0.95 among the 19.
- **Quick** (default): `src.screening.screen(keep=8)` + default hyperparameters.
  **Full** (thesis method): `screen(keep=14)` → `src.robust_ga.RobustGA` (pop 10, 8 generations,
  2 search seeds, playoff 3 × top 8) with a live per-generation callback → Optuna
  (`src.lab._tune`, 10 trials).
- Final model: one call to `src.nested_cv._score_on_holdout` (ensemble of 3 / 5 networks,
  honest early stopping). The same call predicts today's rows and every Shapley coalition
  row, so every number comes from one ensemble. Shapley values are exact (2^k coalitions,
  baseline = training median) when N·2^k ≤ 1,000,000, otherwise permutation-sampled within
  the same budget (still sums exactly to the prediction).
- Model card: 5-fold stratified CV of GA-ANN vs all-features ANN vs persistence (R², Spearman,
  top-20% capture). Selection ran on all training rows (non-nested, as in the thesis), so CV
  is optimistic; the trust grade uses the backtest when there is one, and is capped at B
  otherwise.

## Layout

```
webapp/
  backend/
    app/        FastAPI app (main.py), settings (config.py, CR_* env vars), SQLAlchemy models (db.py), schemas, routers
    services/   mining, prep, shapley, ga_progress, pipeline, modelcard, present, research, compare, report_pdf
    worker/     runner.py (SQLite job queue, one subprocess per job, cancel = kill process tree, timeouts), job.py, main.py
    scripts/    seed_examples.py
    tests/      fixture_repo.py, test_units.py, test_e2e.py
    storage/    (runtime) changeradar.db, analyses/<id>/, clones/
  frontend/     React + TypeScript + Vite, Tailwind 4, Radix, TanStack Query/Table/Virtual, ECharts
  dev.py        starts API + Vite together
```

Jobs: the analysis table is the queue (no Redis). By default the runner is a thread inside the
API (`CR_EMBEDDED_WORKER=1`); with `CR_EMBEDDED_WORKER=0` run `python -m worker.main` separately.
Each analysis runs as `python -m worker.job <id>` in its own process and reports progress as rows
in the `event` table, which the API streams to the browser as server-sent events.

Useful settings: `CR_MAX_RUNNING` (parallel jobs, default 1), `CR_JOB_TIMEOUT` (s, default 4 h),
`CR_MAX_FILES` (8000), `CR_MAX_REPO_MB` (1500), `CR_TRAIN_WORKERS` (CPU processes for the GA/CV),
`CR_STORAGE`, `CR_RATE_LIMIT` (analyses per IP per hour).

API types for the frontend are generated from the OpenAPI schema:
`cd backend; python -m app.export_openapi ../frontend/openapi.json; cd ../frontend; npm run gen:api`.
