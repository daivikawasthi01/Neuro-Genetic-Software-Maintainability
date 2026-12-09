"""One analysis, end to end: clone, mine three snapshots, select, tune, train,
predict, explain, cross-validate, backtest, save.

T is the HEAD commit date (or the last commit before the requested as-of date).

  A      features at T - w, label = commits in (T - w, T]     training rows
  Today  features at T, label unknown (0)                     prediction rows
  B      features at T - 2w, label = commits in (T - 2w, T - w]
         backtest: a model trained on B is scored on A's rows, whose labels are
         what really happened. Only when there are >= 2w + 1 months of history.

Rows with code_age_days == 0 are dropped (thesis rule). Preprocessing is fitted
on the training rows and applied unchanged to the others (services/prep.py).

Quick mode: src.screening.screen(keep=8), default hyperparameters.
Full mode:  screen(keep=14), the robust GA, Optuna tuning (src.lab._tune).
Either way the final model is ONE call to src.nested_cv._score_on_holdout: an
ensemble with honest early stopping that predicts the today rows and every
Shapley coalition row in one pass, so every number comes from one ensemble.

This module runs inside a job process (worker/job.py), never in the API.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from app import config
from app.db import Analysis, FilePrediction, dumps, put_artifact, session_scope
from services import mining, present
from services.events import Reporter
from services.features import CATEGORY, LABEL, ORIG19, feature_info
from services.prep import TARGET, Prep
from services.shapley import ShapPlan

HP_KEYS = ("lr", "hidden1", "hidden2", "hidden3", "dropout", "weight_decay", "batch_size", "use_bn")

LIMITATIONS = [
    "Predicts relative risk (which files first), not exact commit counts. Counts are "
    "shown as approximate (≈).",
    "Trained only on this repository's own history; nothing is learned from other projects.",
    "Features and hyperparameters were selected on all training rows (the thesis' "
    "non-nested protocol), so the cross-validated accuracy is optimistic. The backtest is "
    "the honest, out-of-time check.",
    "The label counts commits that touch a file, whatever their purpose; it measures "
    "attention, not defects.",
    "Files are listed at the analysed commit: files deleted before it, tests, docs, "
    "examples, vendored code and plain JavaScript are not analysed.",
]


class PipelineError(RuntimeError):
    """A failure with a message meant for the user."""


def _months_between(a: datetime, b: datetime) -> float:
    return (b - a).days / 30.44


def _n(v) -> str:
    return "{:,}".format(int(v))


def run_analysis(analysis_id: str) -> None:
    rep = Reporter(analysis_id)
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        settings = a.settings
        url, branch, mode, window = a.url, a.branch, a.mode, a.window_months
    seed = int(settings.get("seed", config.SEED))
    clone_dir = config.STORAGE_DIR / "clones" / analysis_id
    workdir = config.analysis_dir(analysis_id)
    t_start = time.perf_counter()
    try:
        _run(analysis_id, rep, settings, url, branch, mode, window, seed, clone_dir, workdir)
        rep.log("Finished in %.0f s." % (time.perf_counter() - t_start))
    except PipelineError as e:
        rep.log(str(e), "error")
        rep.fail(rep.current, str(e))
    except mining.MiningError as e:
        msg = "Git failed: %s" % e
        rep.log(msg, "error")
        rep.fail(rep.current, msg)
    except Exception as e:            # unexpected: keep the traceback in the job log
        tb = traceback.format_exc()
        print(tb, flush=True)
        rep.log(tb[-1500:], "error")
        rep.fail(rep.current, "Unexpected error (%s): %s" % (type(e).__name__, str(e)[:300]))
    finally:
        if not config.KEEP_CLONES:
            mining.remove_clone(clone_dir)


def _run(analysis_id, rep: Reporter, settings, url, branch, mode, window, seed, clone_dir, workdir):
    full = mode == "full"
    n_seeds = config.FULL_N_SEEDS if full else config.QUICK_N_SEEDS
    pre = settings.get("preflight") or {}

    # -- pre-flight ---------------------------------------------------------------
    rep.start("preflight")
    langs = ", ".join(k for k in (pre.get("languages") or {}) if k in ("Python", "Java", "TypeScript", "C#"))
    rep.done("preflight", "%s · %s MB · %s" % (pre.get("language") or "?", pre.get("size_mb", "?"),
                                               langs or "languages unknown"))

    # -- clone ----------------------------------------------------------------------
    rep.start("clone", "cloning %s (full history, no checkout)" % url)
    info = mining.clone(url, branch, clone_dir)
    if settings.get("as_of"):
        when = datetime.fromisoformat(settings["as_of"]).replace(tzinfo=timezone.utc)
        sha = mining.resolve_as_of(clone_dir, when)
        mining._git(["update-ref", "HEAD", sha], cwd=clone_dir)
        info = mining.head_info(clone_dir)
        rep.log("Analysing as of %s: commit %s." % (when.date(), sha[:10]))
    T = info["date"]
    A_date = T - relativedelta(months=window)
    B_date = T - relativedelta(months=2 * window)
    first = info["first_commit"] or T
    history_months = _months_between(first, T)
    with session_scope() as s:
        a = s.get(Analysis, analysis_id)
        a.commit_sha = info["sha"]
        a.as_of = T
    rep.done("clone", "%s commits · history since %s · HEAD %s"
             % (_n(info["n_commits"]), first.date().isoformat(), info["sha"][:10]))
    if first > A_date - relativedelta(days=7):
        raise PipelineError("The repository has %.1f months of history; at least %d are needed "
                            "to learn from one full window." % (history_months, window + 1))
    backtest_ok = first < B_date - relativedelta(days=7)

    files = mining.list_source_files(clone_dir)
    if not files:
        raise PipelineError("No supported source files found. ChangeRadar reads Python, Java, "
                            "TypeScript (.ts/.tsx) and C#; plain JavaScript, tests, docs and "
                            "files at the repository root are not analysed.")
    if len(files) > config.MAX_SOURCE_FILES:
        rep.log("%s source files; analysing the first %s in path order."
                % (_n(len(files)), _n(config.MAX_SOURCE_FILES)), "warning")
        files = files[:config.MAX_SOURCE_FILES]

    # -- mine past snapshots -----------------------------------------------------------
    rep.start("mine_past", "indexing git history")
    miner = mining.Miner(clone_dir, window)
    n_snap = 2 if backtest_ok else 1

    def prog(label, offset):
        def cb(i, n):
            rep.detail("mine_past", "%s: %s / %s files" % (label, _n(i), _n(n)),
                       partial=(offset + i / max(n, 1)) / n_snap)
        return cb

    rows_A = mining.clean_rows(miner.snapshot(files, A_date, prog("snapshot %s" % A_date.date(), 0)))
    rows_B = []
    if backtest_ok:
        rows_B = mining.clean_rows(miner.snapshot(files, B_date, prog("snapshot %s" % B_date.date(), 1)))
    rep.done("mine_past", "%s of %s files existed on %s%s"
             % (_n(len(rows_A)), _n(len(files)), A_date.date(),
                (" · %s on %s" % (_n(len(rows_B)), B_date.date())) if backtest_ok else ""))

    # -- mine today ------------------------------------------------------------------------
    rep.start("mine_today", "mining %s files at %s" % (_n(len(files)), T.date()))
    rows_T = mining.clean_rows(miner.snapshot(
        files, T, lambda i, n: rep.detail("mine_today", "%s / %s files" % (_n(i), _n(n)), i / max(n, 1))))
    hist = {}
    for r in rows_T:
        hist[r["file_name"]] = miner.history(r["file_name"], T, 24)
    if miner.parse_errors:
        rep.log("%d file versions could not be parsed and were skipped." % miner.parse_errors, "warning")
    miner.close()
    if not config.KEEP_CLONES:
        mining.remove_clone(clone_dir)
    rep.done("mine_today", "mined %s files · clone deleted" % _n(len(rows_T)))

    dfA, dfT = pd.DataFrame(rows_A), pd.DataFrame(rows_T)
    if dfA.empty or dfT.empty:
        raise PipelineError("No source file has history before %s." % A_date.date())
    n_changed = int((dfA[TARGET] > 0).sum())
    if len(dfA) < config.MIN_TRAIN_ROWS or n_changed < config.MIN_CHANGED_ROWS:
        raise PipelineError(
            "Too little to learn from: %d files existed %d months ago and %d of them changed "
            "since (the minimum is %d files with %d changed)."
            % (len(dfA), window, n_changed, config.MIN_TRAIN_ROWS, config.MIN_CHANGED_ROWS))
    if len(dfA) < config.THESIS_MIN_ROWS or n_changed < config.THESIS_MIN_CHANGED:
        rep.log("Below the thesis' inclusion rule (%d files, %d changed): results are less "
                "reliable." % (config.THESIS_MIN_ROWS, config.THESIS_MIN_CHANGED), "warning")

    # -- main model: fit on A, predict today ---------------------------------------------------
    main = _fit_and_predict(rep, "main", dfA, dfT, full, seed, n_seeds, workdir, settings,
                            stage_keys=("select", "tune", "train", "predict", "explain"))

    # -- cross-validation for the model card ------------------------------------------------------
    rep.start("validate", "5-fold CV: GA-ANN, all-features ANN, last year's commits")
    from services.modelcard import cross_validate
    cv = cross_validate(main["train_df"], main["kept"], main["mask"], main["hp"], main["hp_all"],
                        target=TARGET, n_seeds=n_seeds, n_folds=config.CV_FOLDS, seed=seed,
                        progress=lambda m: rep.detail("validate", m))
    ga_cv = next(x for x in cv["arms"] if x["key"] == "ga_ann")
    rep.done("validate", "CV R² %s · Spearman %s · top-20%% capture %s"
             % (present._fmt(ga_cv["r2"]), present._fmt(ga_cv["spearman"]),
                present._pct(ga_cv["capture20"])))

    # -- backtest -----------------------------------------------------------------------------------
    backtest = {"available": False}
    if not backtest_ok:
        backtest["reason"] = ("Needs at least %d months of history; this repository has %.0f."
                              % (2 * window + 1, history_months))
        rep.skip("backtest", backtest["reason"])
    else:
        dfB = pd.DataFrame(rows_B)
        nb_changed = int((dfB[TARGET] > 0).sum()) if not dfB.empty else 0
        if len(dfB) < config.MIN_TRAIN_ROWS or nb_changed < config.MIN_CHANGED_ROWS:
            backtest["reason"] = ("Only %d files existed on %s (%d changed in the following "
                                  "window): too few to train the backtest model."
                                  % (len(dfB), B_date.date(), nb_changed))
            rep.skip("backtest", backtest["reason"])
        else:
            rep.start("backtest", "training on %s, scoring on %s" % (B_date.date(), A_date.date()))
            bt = _fit_and_predict(rep, "backtest", dfB, dfA, full, seed, n_seeds, workdir, settings,
                                  stage_keys=None)
            backtest = _backtest_payload(bt, dfA, B_date, A_date, T)
            m = backtest["metrics"]
            rep.done("backtest", "top 20%% caught %s of next-year changes (last year's counts: %s)"
                     % (present._pct(m["model"]["capture20"]), present._pct(m["persistence"]["capture20"])))

    # -- save -----------------------------------------------------------------------------------------
    rep.start("save")
    _save(analysis_id, main, cv, backtest, hist, info, T, A_date, B_date, window, mode, seed,
          n_seeds, settings, len(files))
    rep.done("save", "%s files saved" % _n(len(main["today_df"])))
    rep.finish()


# ------------------------------------------------------------------------------------------------
def _fit_and_predict(rep, tag, train_raw, pred_raw, full, seed, n_seeds, workdir, settings,
                     stage_keys):
    """Preprocess, select, tune, train once and predict `pred_raw` rows plus their Shapley
    coalitions. With stage_keys=None (backtest) progress goes to the backtest stage."""
    from src.lab import _tune
    from src.nested_cv import _score_on_holdout
    from src.screening import screen

    sk = dict(zip(("select", "tune", "train", "predict", "explain"), stage_keys or (None,) * 5))

    def start(key, detail=None):
        if sk[key]:
            rep.start(sk[key], detail)
        elif detail:
            rep.detail("backtest", detail)

    def done(key, detail=None):
        if sk[key]:
            rep.done(sk[key], detail)

    def skip(key, reason):
        if sk[key]:
            rep.skip(sk[key], reason)

    prep = Prep.fit(train_raw)
    train_df = prep.apply(train_raw)
    pred_df = prep.apply(pred_raw, require_target=tag == "backtest")
    kept = prep.kept
    if prep.dropped and tag == "main":
        rep.log("Correlation filter (|r| > 0.95) dropped: %s."
                % ", ".join("%s (with %s)" % (d["feature"], "/".join(d["with"])) for d in prep.dropped))
    y = train_df[TARGET].values.astype(float)
    X = train_df[kept].values.astype(float)

    # -- select ------------------------------------------------------------------
    ga_result, screened = None, None
    if not full:
        start("select", "ranking %d features (random forest + mutual information)" % len(kept))
        selected, scr = screen(X, y, kept, keep=config.QUICK_SCREEN_KEEP, seed=seed)
        screened = list(selected)
        done("select", "kept %d of %d features" % (len(selected), len(kept)))
    else:
        start("select", "screening to %d features" % config.FULL_SCREEN_KEEP)
        screened, scr = screen(X, y, kept, keep=config.FULL_SCREEN_KEEP, seed=seed)
        ga_csv = os.path.join(workdir, "%s_ga_train.csv" % tag)
        train_df[screened + [TARGET]].to_csv(ga_csv, index=False)
        from services.ga_progress import ProgressGA
        pop = int(settings.get("ga_population", config.GA_POPULATION))
        gens = int(settings.get("ga_generations", config.GA_GENERATIONS))

        def on_gen(p):
            p["phase"] = tag
            rep.ga(p)
            msg = ("gen %d/%d · best fitness %.3f · CV R² %.3f · %d features"
                   % (p["generation"], p["generations"], p["best_fitness"],
                      p["cv_r2"] if p["cv_r2"] is not None else float("nan"), p["n_features"]))
            if sk["select"]:
                rep.detail("select", msg, partial=p["generation"] / max(1, p["generations"]))
            else:
                rep.detail("backtest", "backtest GA " + msg)

        def on_phase(name, n):
            rep.log("%sGA playoff: re-scored the best %d subsets on fresh partitions."
                    % ("Backtest " if tag == "backtest" else "", n))

        ga = ProgressGA(csv_file=ga_csv, population_size=pop, generations=gens, base_seed=seed,
                        checkpoint_path=os.path.join(workdir, "%s_ga_ck.json" % tag),
                        results_path=os.path.join(workdir, "%s_ga.json" % tag),
                        search_seeds=config.GA_SEARCH_SEEDS, playoff_seeds=config.GA_PLAYOFF_SEEDS,
                        playoff_top=config.GA_PLAYOFF_TOP, on_generation=on_gen, on_phase=on_phase)
        res = ga.evolve()
        selected = [f for f in kept if f in set(res["feature_names"])]
        ga_result = {"history": [dict(h, cv_r2=1.0 - h["best_mse"] / ga.reference_mse)
                                 for h in res["history"]],
                     "best_fitness": res["best_fitness"], "best_mse": res["best_mse"],
                     "search_mse": res["search_mse"], "reference_mse": float(ga.reference_mse),
                     "playoff_cv_r2": 1.0 - res["best_mse"] / ga.reference_mse,
                     "search_argmax_changed": res["search_argmax_changed"],
                     "evaluations": res["cache_size"], "screened": screened,
                     "settings": {"population": pop, "generations": gens, "alpha": ga.alpha,
                                  "beta": ga.beta, "search_seeds": config.GA_SEARCH_SEEDS,
                                  "playoff_seeds": config.GA_PLAYOFF_SEEDS,
                                  "playoff_top": config.GA_PLAYOFF_TOP, "base_seed": seed,
                                  "epochs": ga.n_epochs}}
        done("select", "GA kept %d of %d screened features" % (len(selected), len(screened)))
    mask = [int(f in selected) for f in kept]

    # -- tune ----------------------------------------------------------------------
    if not full:
        hp, hp_all = dict(config.DEFAULT_HP), dict(config.DEFAULT_HP)
        skip("tune", "Quick mode uses default hyperparameters")
    else:
        start("tune", "Optuna, %d trials on the selected features" % config.TUNE_TRIALS)
        train_csv = os.path.join(workdir, "%s_train.csv" % tag)
        train_df[kept + [TARGET]].to_csv(train_csv, index=False)
        hp = _tune(train_csv, mask, config.TUNE_TRIALS, seed, workdir, "%s_ga" % tag)
        if tag == "main":
            if sk["tune"]:
                rep.detail("tune", "Optuna, %d trials on all features (reference arm)"
                           % config.TUNE_TRIALS, partial=0.5)
            hp_all = _tune(train_csv, None, config.TUNE_TRIALS, seed, workdir, "%s_all" % tag)
        else:
            hp_all = None
        hp = {k: hp[k] for k in HP_KEYS if k in hp}
        hp_all = {k: hp_all[k] for k in HP_KEYS if k in hp_all} if hp_all else None
        done("tune", "lr %.4g · layers %s/%s/%s · dropout %.2f · batch %s"
             % (hp["lr"], hp["hidden1"], hp["hidden2"], hp.get("hidden3", 0), hp["dropout"],
                hp["batch_size"]))

    # -- train + predict + coalitions in one call ---------------------------------------
    baseline = train_df[selected].median().values.astype(float)
    Xp = pred_df[selected].values.astype(float)
    plan = ShapPlan(Xp, baseline, budget=config.SHAP_BUDGET, seed=seed)
    start("train", "ensemble of %d networks · %s prediction rows (%s files + %s Shapley "
          "coalitions)" % (n_seeds, _n(len(Xp) + plan.n_rows), _n(len(Xp)), _n(plan.n_rows)))
    test_df = pd.DataFrame(np.vstack([Xp.astype(np.float32), plan.rows()]), columns=selected)
    test_df[TARGET] = 0.0
    if tag == "backtest":
        test_df.loc[: len(Xp) - 1, TARGET] = pred_df[TARGET].values.astype(float)
    res = _score_on_holdout(train_df[selected + [TARGET]], test_df, selected, None, hp,
                            seed=seed, n_seeds=n_seeds)
    y_pred = np.asarray(res["y_pred"], float).ravel()
    done("train", "%d networks, honest early stopping on rows carved from the training data"
         % n_seeds)

    start("predict")
    pred_today = y_pred[: len(Xp)]
    done("predict", "predicted %s files" % _n(len(pred_today)))

    start("explain", "Shapley values (%s, %d features)" % (plan.method, len(selected)))
    phi, f0 = plan.values(pred_today, y_pred[len(Xp):])
    done("explain", "%s Shapley values on %d features%s"
         % ("exact" if plan.method == "exact" else "sampled", len(selected),
            "" if plan.method == "exact" else " (%d permutations per file)" % plan.n_perm))

    return {"prep": prep, "train_df": train_df, "today_df": pred_df, "kept": kept,
            "selected": selected, "mask": mask, "screened": screened, "hp": hp, "hp_all": hp_all,
            "ga": ga_result, "pred": pred_today, "phi": phi, "f0": f0, "baseline": baseline,
            "shap_method": plan.method, "shap_permutations": plan.n_perm,
            "screen_scores": scr}


def _backtest_payload(bt, dfA_raw, B_date, A_date, T) -> dict:
    df = bt["today_df"]                       # A rows, preprocessed with B's caps
    y = df[TARGET].values.astype(float)
    pred = bt["pred"]
    persist = df["recent_commit_frequency"].values.astype(float)
    model = present.scores(y, pred)
    pers = present.scores(y, persist)
    paths = df["file_name"].astype(str).tolist()
    phi = bt["phi"]
    sel = bt["selected"]

    def driver(i):
        if phi.size == 0:
            return None, None
        j = int(np.argmax(np.abs(phi[i])))
        return LABEL[sel[j]], float(phi[i, j])

    err = pred - y
    under = np.argsort(err)[:10]
    over = np.argsort(-err)[:10]

    def miss(i):
        d, e = driver(i)
        return {"path": paths[i], "actual": float(y[i]), "predicted": round(float(pred[i]), 2),
                "last_year": float(df["raw_recent_commit_frequency"].values[i]),
                "driver": d, "driver_effect": e}

    idx = np.arange(len(y))
    if len(idx) > config.MAX_SCATTER_POINTS:
        idx = np.random.default_rng(0).choice(idx, config.MAX_SCATTER_POINTS, replace=False)
    cap = model["capture20"]
    headline = ("The top 20%% of flagged files contained %.0f%% of the next %s's changes "
                "(last year's commit counts: %.0f%%; random order: 20%%)."
                % (100 * (cap or 0), "year" if (A_date - B_date).days > 300 else "window",
                   100 * (pers["capture20"] or 0)))
    return {
        "available": True,
        "train_snapshot": B_date.isoformat(), "score_snapshot": A_date.isoformat(),
        "truth_window": [A_date.isoformat(), T.isoformat()],
        "n_train_rows": int(len(bt["train_df"])), "n_rows": int(len(y)),
        "selected_features": sel,
        "metrics": {"model": model, "persistence": pers, "random_capture20": 0.2},
        "headline": headline,
        "scatter": [{"path": paths[i], "actual": float(y[i]), "predicted": round(float(pred[i]), 3)}
                    for i in idx],
        "lift": present.lift_curve(y, {"model": pred, "persistence": persist}),
        "misses": {"under": [miss(int(i)) for i in under if err[i] < 0],
                   "over": [miss(int(i)) for i in over if err[i] > 0]},
        "hyperparams": bt["hp"],
        "ga": bt["ga"],
    }


def _similar(df: pd.DataFrame, kept: list[str], k: int = 5) -> list[list[tuple[int, float]]]:
    from sklearn.neighbors import NearestNeighbors
    X = df[kept].values.astype(float)
    X = np.sign(X) * np.log1p(np.abs(X))
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    n_nb = min(k + 1, len(X))
    nn = NearestNeighbors(n_neighbors=n_nb).fit(X)
    dist, ind = nn.kneighbors(X)
    out = []
    for i in range(len(X)):
        out.append([(int(j), float(d)) for j, d in zip(ind[i], dist[i]) if j != i][:k])
    return out


def _save(analysis_id, main, cv, backtest, hist, info, T, A_date, B_date, window, mode, seed,
          n_seeds, settings, n_listed):
    from app.db import Artifact, Event  # noqa: F401  (ensure models are registered)
    df = main["today_df"]
    pred = np.clip(main["pred"], 0, None)
    paths = df["file_name"].astype(str).tolist()
    actual = df["raw_recent_commit_frequency"].values.astype(float)
    ranks = present.rank_files(pred, tiebreak=actual, names=paths)
    actual_pct = present.percentile_of(actual)
    sel = main["selected"]
    phi = main["phi"]
    sims = _similar(df, main["kept"])

    files = []
    for i, p in enumerate(paths):
        j = int(np.argmax(np.abs(phi[i]))) if phi.size else None
        lang = mining.LANGUAGE_NAMES.get(str(df["language"].values[i]), str(df["language"].values[i]))
        files.append({
            "path": p, "folder": p.rsplit("/", 1)[0] if "/" in p else "", "language": lang,
            "loc": float(df["raw_loc"].values[i]), "predicted": float(pred[i]),
            "rank": int(ranks["rank"][i]), "percentile": float(ranks["percentile"][i]),
            "top_pct": float(ranks["top_pct"][i]), "band": ranks["band"][i],
            "actual_last_year": float(actual[i]), "actual_percentile": float(actual_pct[i]),
            "trend": present.trend_of(float(pred[i]), float(actual[i])),
            "driver": sel[j] if j is not None else None,
            "driver_label": LABEL[sel[j]] if j is not None else None,
            "driver_effect": float(phi[i, j]) if j is not None else None,
        })

    # feature statistics over today's rows (raw values) for the metrics table
    stats = {}
    for f in ORIG19:
        v = df["raw_" + f].values.astype(float)
        stats[f] = {"median": float(np.median(v)), "p10": float(np.quantile(v, 0.1)),
                    "p90": float(np.quantile(v, 0.9)), "min": float(v.min()), "max": float(v.max()),
                    "quantiles": [float(q) for q in np.quantile(v, np.linspace(0, 1, 101))]}

    imp = present.importance(phi, sel)
    by_area = present.breakdown(paths, pred, present.area_of)
    by_lang = present.breakdown([f["language"] for f in files], pred, lambda x: x)
    cv_arm = {a["key"]: a for a in cv["arms"]}
    if backtest.get("available"):
        trust = present.trust_grade(backtest["metrics"]["model"], backtest["metrics"]["persistence"],
                                    "backtest")
    else:
        trust = present.trust_grade(cv_arm["ga_ann"], cv_arm["persistence"], "cv")
    ins = present.insights(files, imp, trust, by_area, by_lang, backtest)
    total = float(pred.sum())
    order = np.argsort(-pred)
    k20 = max(1, int(round(0.2 * len(pred))))
    top20_share = float(pred[order[:k20]].sum() / total) if total > 0 else None
    langs_count = {}
    for f in files:
        langs_count[f["language"]] = langs_count.get(f["language"], 0) + 1

    summary = {
        "n_files": len(files), "n_listed": n_listed, "n_train_rows": int(len(main["train_df"])),
        "n_backtest_rows": backtest.get("n_rows"),
        "top20_share": top20_share, "predicted_total": total,
        "riskiest_folder": by_area[0]["name"] if by_area else None,
        "riskiest_folder_share": by_area[0]["share"] if by_area else None,
        "trust": trust, "selected_features": sel, "n_selected": len(sel),
        "n_available": len(main["kept"]), "languages": langs_count,
        "dates": {"today": T.isoformat(), "train_snapshot": A_date.isoformat(),
                  "backtest_snapshot": B_date.isoformat() if backtest.get("available") else None},
        "backtest_available": bool(backtest.get("available")),
        "insights": ins,
    }
    overview = {
        "top_files": sorted(files, key=lambda f: f["rank"])[:10],
        "distribution": present.histogram(pred),
        "by_folder": by_area[:15], "by_language": by_lang,
        "band_counts": {b: sum(1 for f in files if f["band"] == b) for b, _ in present.BANDS},
    }
    model_card = {
        "features": [dict(fi, selected=fi["name"] in sel, available=fi["name"] in main["kept"],
                          screened=fi["name"] in (main["screened"] or []),
                          screen_score=main["screen_scores"].get(fi["name"]))
                     for fi in feature_info()],
        "selected_features": sel, "n_selected": len(sel), "n_available": len(main["kept"]),
        "dropped_correlated": main["prep"].dropped,
        "ga": main["ga"], "hyperparams": main["hp"], "hyperparams_all": main["hp_all"],
        "hyperparams_source": "optuna" if mode == "full" else "defaults",
        "cv": {k: v for k, v in cv.items() if k != "oof"},
        "importance": imp,
        "shap": {"method": main["shap_method"], "permutations": main["shap_permutations"],
                 "baseline": {f: float(b) for f, b in zip(sel, main["baseline"])},
                 "baseline_prediction": float(main["f0"])},
        "training": {"n_train_rows": int(len(main["train_df"])),
                     "n_changed_rows": int((main["train_df"][TARGET] > 0).sum()),
                     "n_predict_rows": len(files), "train_snapshot": A_date.isoformat(),
                     "label_window": [A_date.isoformat(), T.isoformat()],
                     "today": T.isoformat(), "commit_sha": info["sha"], "seed": seed,
                     "pipeline_version": config.PIPELINE_VERSION, "mode": mode,
                     "n_seeds": n_seeds, "window_months": window,
                     "caps": main["prep"].caps,
                     "honest_stopping": True, "loss": "MSE on log1p(commits), Duan smearing",
                     "input_scaling": "min-max, fitted on the fitting rows"},
        "limitations": LIMITATIONS, "trust": trust,
    }
    tree = present.build_tree(files)

    with session_scope() as s:
        s.query(FilePrediction).filter(FilePrediction.analysis_id == analysis_id).delete()
        objs = []
        for i, f in enumerate(files):
            raw = {feat: float(df["raw_" + feat].values[i]) for feat in ORIG19}
            shap = {"base": float(main["f0"]), "prediction": float(pred[i]),
                    "method": main["shap_method"],
                    "items": [{"feature": feat, "phi": float(phi[i, j]),
                               "value": raw[feat], "baseline_value": float(main["baseline"][j])}
                              for j, feat in enumerate(sel)]}
            counts, authors = hist.get(f["path"], ([0] * 24, 0))
            similar = [{"path": paths[j], "distance": round(d, 4), "predicted": float(pred[j]),
                        "band": ranks["band"][j]} for j, d in sims[i]]
            objs.append(FilePrediction(
                analysis_id=analysis_id, path=f["path"], folder=f["folder"], language=f["language"],
                loc=f["loc"], predicted=f["predicted"], rank=f["rank"], percentile=f["percentile"],
                top_pct=f["top_pct"], band=f["band"], actual_last_year=f["actual_last_year"],
                trend=f["trend"], driver=f["driver"], driver_effect=f["driver_effect"],
                authors_12m=int(authors), features_json=dumps(raw), shap_json=dumps(shap),
                history_json=json.dumps(counts), similar_json=dumps(similar)))
        s.bulk_save_objects(objs)
        put_artifact(s, analysis_id, "overview", overview)
        put_artifact(s, analysis_id, "model_card", model_card)
        put_artifact(s, analysis_id, "backtest", backtest)
        put_artifact(s, analysis_id, "feature_stats", stats)
        put_artifact(s, analysis_id, "treemap", tree)
        put_artifact(s, analysis_id, "history_months", mining.month_labels(T, 24))
        a = s.get(Analysis, analysis_id)
        a.summary_json = dumps(summary)
