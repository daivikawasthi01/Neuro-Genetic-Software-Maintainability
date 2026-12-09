"""Experiment runner: nested CV with the honest protocol and configurable arms.

Every arm in a run sees the same outer folds, and within a fold every ANN arm
early-stops on the same rows carved from the training block, so comparisons
between arms are exactly paired. Nothing an arm selects or tunes ever sees the
held-out fold.

Arms
----
ANN arms (scored by src.nested_cv._score_on_holdout, honest stopping):
  all            all features, tuned in-fold, seed-ensembled
  all_single     all features, one network -- isolates the ensembling gain
  all_legacy     all features, one network, early-stopping on the scored rows
                 as the historical protocol did -- measures that optimism
  ga             the original GA (single partition per generation, argmax)
  screen_only    the in-fold screen's top features, no GA -- the control that
                 tells whether the GA adds anything beyond the screen
  ga_robust      screen, then the robust GA (repeated fixed partitions,
                 held-back playoff)
  all_plr        `all` with PLR numerical embeddings (NEURO_EMBED=plr)
  ga_robust_plr  ga_robust's mask, scored with the PLR network -- the mask is
                 reused, so the difference is the architecture alone
  all_bag        `all` as a bagged ensemble of n_bag networks (NEURO_BAG=1)
  ga_robust_bag  ga_robust's mask, same bagged ensemble
  ga_acc         the robust GA with the size penalty cut to ga_acc_beta
                 (default 0.05): accuracy drives the search, size breaks ties
  cat_*          feature-category ablation: cat_A structural, cat_B textual,
                 cat_C evolutionary, and their unions (cat_AB, cat_AC, cat_BC,
                 cat_ABC = every mined feature, no constructed ones); `all` is
                 the full pool including the constructed (fc_) features. Each
                 uses the `all` arm's in-fold hyperparameters, so only the
                 inputs differ
  *_refit        all_refit / ga_robust_refit / ga_acc_refit: the twin arm's
                 mask and hyperparameters, each network retrained on all
                 training rows once honest stopping has picked the epoch
                 (NEURO_REFIT=1)
TabPFN arms (round 7; src/tabpfn_model.py, TabPFN v2 as the neural predictor):
  tabpfn         all features, raw count, predictive mean
  tabpfn_log     all features, log1p target with Duan smearing (as the trees)
  ga_tabpfn      the in-fold screen, then the robust GA with TabPFN as the
                 fitness learner (NEURO_LEARNER=tabpfn), scored by tabpfn
Baselines:
  xgb            XGBoost, tuned in-fold on inner CV with n_estimators searched
                 directly -- no early stopping, so nothing to leak
  rf             random forest, untuned
  persistence    last year's commit count (recent_commit_frequency)

Selection scope (--selection)
-----------------------------
  nested (default)  everything an arm selects or tunes is fitted inside each
                    outer training fold, so the held-out fold is never seen
  full              NOT nested -- the first paper's protocol. The screen, the
                    GA, the random subset, the NNCP filter and every Optuna
                    search (ANN and XGBoost) run ONCE on all rows; the fixed
                    masks and hyperparameters are then scored by the same outer
                    folds. Honest stopping still holds (each network stops on
                    rows of its training fold). Scores are optimistic, most of
                    all for the GA, which searches the most: report them as
                    "features selected on the full dataset". First-paper arms,
                    the baselines, the cat_* ablation (RQ2) and ga_acc (RQ4).

Usage
-----
    python -m src.lab --dataset data/zod_clean.csv --output out.json \
        --arms all,all_single,all_legacy,ga,screen_only,ga_robust,xgb,rf,persistence
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.ann_model import SNAPSHOT_COLUMN, feature_columns, input_transform, \
    load_hyperparams, loss_name, snapshot_aware, stratify_bins
from src.reproducibility import DEFAULT_BASE_SEED, seed_everything
from src.constants import CATEGORY_A_STRUCTURAL, CATEGORY_B_TEXTUAL,     CATEGORY_C_EVOLUTIONARY
from src.target import resolve as resolve_target

CATEGORY_MEMBERS = {"A": CATEGORY_A_STRUCTURAL, "B": CATEGORY_B_TEXTUAL,
                    "C": CATEGORY_C_EVOLUTIONARY}

ANN_ARMS = ("all", "all_single", "all_legacy", "ga", "screen_only", "ga_robust",
            "all_plr", "ga_robust_plr", "all_bag", "ga_robust_bag",
            "ga_acc", "all_refit", "ga_robust_refit", "ga_acc_refit",
            "cat_A", "cat_B", "cat_C", "cat_AB", "cat_AC", "cat_BC", "cat_ABC",
            "random_subset", "nncp")
CAT_ARMS = {"cat_A": "A", "cat_B": "B", "cat_C": "C", "cat_AB": "AB",
            "cat_AC": "AC", "cat_BC": "BC", "cat_ABC": "ABC"}
PLR_ARMS = ("all_plr", "ga_robust_plr")
BAG_ARMS = ("all_bag", "ga_robust_bag")
REFIT_ARMS = ("all_refit", "ga_robust_refit", "ga_acc_refit")
# arms that reuse another arm's mask and hyperparameters
TWIN = {"all_single": "all", "all_legacy": "all", "all_bag": "all",
        "all_refit": "all", "ga_robust_bag": "ga_robust",
        "ga_robust_refit": "ga_robust", "ga_acc_refit": "ga_acc",
        **{a: "all" for a in ("cat_A", "cat_B", "cat_C", "cat_AB", "cat_AC",
                              "cat_BC", "cat_ABC")}}
ROBUST_FAMILY = {"ga_robust", "ga_robust_plr", "ga_robust_bag", "ga_robust_refit"}
ACC_FAMILY = {"ga_acc", "ga_acc_refit"}
BASELINE_ARMS = ("xgb", "rf", "persistence", "xgb_ga")
# The first paper's comparison set (round 9), each scored in-fold here:
#   random_subset  the ANN on a uniformly random subset of the same size as
#                  ga_robust's subset in that fold -- does the GA beat chance?
#   xgb_ga         XGBoost (tuned in-fold) on ga_robust's subset
#   nncp           the project's NNCP re-implementation (src/nncp_baseline.py):
#                  structural (category A) features, minus any with |Pearson r|
#                  > 0.95 to an earlier one on the training rows, into the ANN
FIRST_PAPER_ARMS = ("random_subset", "xgb_ga", "nncp")
TABPFN_ARMS = ("tabpfn", "tabpfn_log", "ga_tabpfn")
# arms the non-nested mode (selection="full") supports
# (cat_* ablation arms: fixed masks with the all arm's hyperparameters, as the first
#  paper's RQ2; ga_acc: the robust GA at another size weight --ga-acc-beta, for RQ4)
FULL_OK_ARMS = {"all", "ga_robust", "random_subset", "nncp", "xgb_ga", "xgb", "rf",
                "persistence", "ga_acc", *CAT_ARMS}


@contextlib.contextmanager
def _quiet(enabled=True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def _env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _tune(train_csv, mask, trials, seed, work, tag):
    """In-fold Optuna tuning on `mask`; defaults when trials == 0."""
    os.environ.pop("NEURO_HYPERPARAMS_PATH", None)
    if trials <= 0:
        return load_hyperparams()
    from src.tune import run_tuning
    path = os.path.join(work, "hp_%s.json" % tag)
    with _quiet():
        run_tuning(train_csv, n_trials=trials, base_seed=seed,
                   output_path=path, feature_mask=mask)
    with _env(NEURO_HYPERPARAMS_PATH=path):
        hp = load_hyperparams()
    return hp


def _duan_log_model(model_factory, X_tr, y_tr, X_te):
    """Fit on log1p(y); back-transform with Duan's smearing from training rows."""
    y_log = np.log1p(np.clip(y_tr, 0, None))
    model = model_factory().fit(X_tr, y_log)
    smear = float(np.mean(np.exp(y_log - model.predict(X_tr))))
    return np.clip(np.exp(model.predict(X_te)) * smear - 1.0, 0.0, None)


def _inner_splits(y_tr, seed, age=None, names=None, k=5):
    """Stratified inner folds; with a multi-snapshot block, folds over the
    predicted snapshot's rows and older rows train only (ann_model.snapshot_aware)."""
    if age is None:
        bins = stratify_bins(y_tr)
        n = max(2, min(k, int(np.bincount(bins).min())))
        return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y_tr, bins))
    cur = np.flatnonzero(age == 0)
    bins = stratify_bins(y_tr[cur])
    n = max(2, min(k, int(np.bincount(bins).min())))
    everyone = np.arange(len(y_tr))
    return [snapshot_aware(np.setdiff1d(everyone, cur[b]), cur[b], age, names)
            for _, b in StratifiedKFold(n, shuffle=True, random_state=seed).split(cur, bins)]


def _xgb_factory(p, seed):
    import xgboost as xgb
    return lambda: xgb.XGBRegressor(**p, random_state=seed, n_jobs=4, verbosity=0)


def _xgb_fit(params, X_tr, y_tr, X_te, seed):
    return _duan_log_model(_xgb_factory(params, seed), X_tr, y_tr, X_te)


def _xgb(X_tr, y_tr, X_te, trials, seed, age=None, names=None):
    """Tune on inner CV of the training block, then fit it and predict X_te."""
    return _xgb_fit(_xgb_params(X_tr, y_tr, trials, seed, age, names),
                    X_tr, y_tr, X_te, seed)


def _xgb_params(X_tr, y_tr, trials, seed, age=None, names=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    splits = _inner_splits(y_tr, seed, age, names)

    def factory(p):
        return _xgb_factory(p, seed)

    def objective(t):
        p = dict(
            n_estimators=t.suggest_int("n_estimators", 50, 600),
            max_depth=t.suggest_int("max_depth", 2, 6),
            learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=t.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_weight=t.suggest_float("min_child_weight", 1.0, 10.0, log=True),
            reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
        errs = []
        for a, b in splits:
            pred = _duan_log_model(factory(p), X_tr[a], y_tr[a], X_tr[b])
            errs.append(float(np.mean((pred - y_tr[b]) ** 2)))
        return float(np.mean(errs))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study.best_params


def _rf(X_tr, y_tr, X_te, seed):
    from sklearn.ensemble import RandomForestRegressor
    return _duan_log_model(
        lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                      max_features=0.5, random_state=seed,
                                      n_jobs=-1),
        X_tr, y_tr, X_te)


def _r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    den = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / den) if den > 0 else 0.0


def _jaccard(masks):
    sets = [frozenset(i for i, b in enumerate(m) if b) for m in masks if m]
    vals = [len(a & b) / max(1, len(a | b))
            for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(vals)) if vals else None


def run(csv_file, output, arms, *, n_outer=5, ga_pop=12, ga_gens=8,
        rga_pop=12, rga_gens=8, rga_search_seeds=2, rga_playoff_seeds=3,
        rga_playoff_top=8, screen_keep=14, tune_trials=15, xgb_trials=25,
        n_ensemble=5, n_bag=15, ga_acc_beta=0.05, base_seed=DEFAULT_BASE_SEED,
        extra_csv=None, selection="nested", verbose=False):
    from src.genetic_algorithm import FeatureSelectionGA
    from src.nested_cv import _score_on_holdout
    from src.ranking_metrics import score as rank_score
    from src.robust_ga import RobustGA
    from src.screening import screen

    t0 = time.perf_counter()
    df = pd.read_csv(csv_file)
    target = resolve_target(df)
    feats = feature_columns(df)
    y = df[target].values.astype(float)
    bins = stratify_bins(y)
    n_safe = max(2, min(n_outer, int(np.bincount(bins).min())))
    skf = StratifiedKFold(n_splits=n_safe, shuffle=True, random_state=base_seed)

    unknown = set(arms) - set(ANN_ARMS) - set(BASELINE_ARMS) - set(TABPFN_ARMS)
    if unknown:
        raise ValueError("unknown arms: %s" % sorted(unknown))
    has_persist = "recent_commit_frequency" in df.columns
    if selection not in ("nested", "full"):
        raise ValueError("selection must be 'nested' or 'full', not %r" % selection)
    full = selection == "full"
    if full:
        bad = set(arms) - FULL_OK_ARMS
        if bad or extra_csv:
            raise ValueError("selection=full supports only %s and no --extra-train (got %s)"
                             % (sorted(FULL_OK_ARMS), sorted(bad) or "extra rows"))

    # Older-snapshot rows (round 6): training only. The outer folds split the
    # predicted snapshot (df); each fold then adds the older rows of every
    # file NOT in its test fold, so no test file is ever seen at any snapshot.
    extra = None
    if extra_csv:
        extra = pd.read_csv(extra_csv)
        df[SNAPSHOT_COLUMN] = 0
        missing = [c for c in df.columns if c not in extra.columns]
        if missing:
            raise ValueError("extra rows lack columns: %s" % missing)
        extra = extra[df.columns]
        if not (extra[SNAPSHOT_COLUMN] > 0).all():
            raise ValueError("extra rows must all have %s > 0" % SNAPSHOT_COLUMN)
        print("  + %d older-snapshot training rows (%d snapshots)"
              % (len(extra), extra[SNAPSHOT_COLUMN].nunique()), flush=True)

    preds = {a: np.full(len(y), np.nan) for a in arms}
    fold_r2 = {a: [] for a in arms}
    masks = {a: [] for a in ("ga", "screen_only", "ga_robust", "ga_acc", "ga_tabpfn",
                             "random_subset", "nncp")}
    if {"random_subset", "xgb_ga"} & set(arms) and "ga_robust" not in arms:
        raise ValueError("random_subset and xgb_ga need ga_robust's subset in the same run")
    folds = []
    work = tempfile.mkdtemp(prefix="lab_")

    def select(train_df, train_csv, X_tr, y_tr, seed, i, rec):
        """Every mask the arms need, chosen from these rows only."""
        chosen = {"all": None, "all_single": None, "all_legacy": None,
                  "all_plr": None, "all_bag": None, "all_refit": None}
        for arm, cats in CAT_ARMS.items():
            if arm in arms:
                pool = set()
                for c in cats:
                    pool |= set(CATEGORY_MEMBERS[c])
                chosen[arm] = [int(f in pool) for f in feats]
                if not any(chosen[arm]):
                    raise ValueError("%s selects no feature of %s" % (arm, csv_file))
        if "ga" in arms:
            with _quiet(not verbose):
                ga = FeatureSelectionGA(
                    csv_file=train_csv, population_size=ga_pop,
                    generations=ga_gens, base_seed=seed,
                    checkpoint_path=os.path.join(work, "ck%d.json" % i),
                    results_path=os.path.join(work, "ga%d.json" % i))
                chosen["ga"] = list(ga.evolve()["chromosome"])
        if ({"screen_only", "ga_tabpfn"} | ROBUST_FAMILY | ACC_FAMILY) & set(arms):
            kept, scores = screen(X_tr, y_tr, feats, screen_keep, seed=seed)
            rec["screened"] = kept
            chosen["screen_only"] = [int(f in kept) for f in feats]
            scr_csv = os.path.join(work, "screened%d.csv" % i)
            meta = ["file_name", SNAPSHOT_COLUMN] if extra is not None else []
            train_df[kept + [target] + meta].to_csv(scr_csv, index=False)
            if ROBUST_FAMILY & set(arms):
                with _quiet(not verbose):
                    rga = RobustGA(
                        csv_file=scr_csv, population_size=rga_pop,
                        generations=rga_gens, base_seed=seed,
                        checkpoint_path=os.path.join(work, "rck%d.json" % i),
                        results_path=os.path.join(work, "rga%d.json" % i),
                        search_seeds=rga_search_seeds,
                        playoff_seeds=rga_playoff_seeds,
                        playoff_top=rga_playoff_top)
                    res = rga.evolve()
                sub = dict(zip(kept, res["chromosome"]))
                chosen["ga_robust"] = [int(sub.get(f, 0)) for f in feats]
                chosen["ga_robust_plr"] = chosen["ga_robust"]
                chosen["ga_robust_bag"] = chosen["ga_robust"]
                chosen["ga_robust_refit"] = chosen["ga_robust"]
                rec["ga_robust_argmax_changed"] = res["search_argmax_changed"]
                # per-generation log (best fitness / mse / size) for the
                # convergence figure; reference_mse = var(target), so
                # 1 - mse / reference_mse is the search's CV R2
                rec["ga_robust_history"] = res["history"]
                rec["ga_robust_search"] = {
                    "best_fitness": res["best_fitness"], "best_mse": res["best_mse"],
                    "search_mse": res["search_mse"], "n_selected": res["n_selected"],
                    "n_total": res["n_total"], "reference_mse": float(rga.reference_mse),
                    "alpha": float(rga.alpha), "beta": float(rga.beta)}
            if ACC_FAMILY & set(arms):
                # Same search, same seeds, same screened pool; only the
                # weight on subset size differs. At beta 0.5 one dropped
                # feature is worth ~0.003 R2 at R2 0.7 and ~0.009 at 0.5,
                # so the default search trades real accuracy for size.
                with _quiet(not verbose):
                    aga = RobustGA(
                        csv_file=scr_csv, population_size=rga_pop,
                        generations=rga_gens, base_seed=seed,
                        beta=ga_acc_beta,
                        checkpoint_path=os.path.join(work, "ack%d.json" % i),
                        results_path=os.path.join(work, "aga%d.json" % i),
                        search_seeds=rga_search_seeds,
                        playoff_seeds=rga_playoff_seeds,
                        playoff_top=rga_playoff_top)
                    res = aga.evolve()
                sub = dict(zip(kept, res["chromosome"]))
                chosen["ga_acc"] = [int(sub.get(f, 0)) for f in feats]
                chosen["ga_acc_refit"] = chosen["ga_acc"]
            if "ga_tabpfn" in arms:
                # Same screen, same search and seeds as ga_robust; only
                # the fitness learner differs. Serial: TabPFN runs on the
                # GPU, and CUDA cannot be used from forked workers.
                with _env(NEURO_LEARNER="tabpfn", NEURO_WORKERS="1"), \
                        _quiet(not verbose):
                    tga = RobustGA(
                        csv_file=scr_csv, population_size=rga_pop,
                        generations=rga_gens, base_seed=seed,
                        checkpoint_path=os.path.join(work, "tck%d.json" % i),
                        results_path=os.path.join(work, "tga%d.json" % i),
                        search_seeds=rga_search_seeds,
                        playoff_seeds=rga_playoff_seeds,
                        playoff_top=rga_playoff_top)
                    res = tga.evolve()
                sub = dict(zip(kept, res["chromosome"]))
                chosen["ga_tabpfn"] = [int(sub.get(f, 0)) for f in feats]
        if "random_subset" in arms:
            k = max(1, sum(chosen["ga_robust"]))
            pick = set(np.random.default_rng(seed + 7919).choice(len(feats), k, replace=False))
            chosen["random_subset"] = [int(j in pick) for j in range(len(feats))]
        if "nncp" in arms:
            struct = [f for f in feats if f in CATEGORY_A_STRUCTURAL]
            corr = train_df[struct].corr(method="pearson").abs().values
            keep = [f for a, f in enumerate(struct)
                    if not any(corr[b, a] > 0.95 for b in range(a))]
            chosen["nncp"] = [int(f in keep) for f in feats]
            if not any(chosen["nncp"]):
                raise ValueError("nncp selects no structural feature in %s" % csv_file)
        return chosen

    print("%s | rows %d | features %d | folds %d | loss %s | inputs %s"
          % (os.path.basename(csv_file), len(df), len(feats), n_safe,
             loss_name(), input_transform()), flush=True)
    try:
        deadline = float(os.environ.get("LAB_DEADLINE", "0") or 0)
        hp_cache_full, xgb_full, full_csv = {}, {}, None
        X_all = df[feats].values.astype(float)
        if full:
            seed_everything(base_seed)
            full_csv = os.path.join(work, "full.csv")
            df.to_csv(full_csv, index=False)
            full_rec = {}
            chosen_full = select(df.copy(), full_csv, X_all, y, base_seed, 0, full_rec)
            print("  selection on ALL rows (not nested): %s" % "  ".join(
                "%s %d" % (a, sum(chosen_full[a])) for a in ("ga_robust", "random_subset", "nncp")
                if chosen_full.get(a)), flush=True)
        for i, (tr, te) in enumerate(skf.split(df, bins), start=1):
            # Kaggle kills a session at 12 hours and can lose its output, so
            # stop starting folds once another would not fit. Completed folds
            # are already on disk, marked incomplete.
            if deadline and folds:
                per_fold = np.mean([f["seconds"] for f in folds])
                if time.time() + 1.15 * per_fold > deadline:
                    print("  deadline: stopping after %d folds" % len(folds), flush=True)
                    break
            fs = time.perf_counter()
            seed = base_seed + i
            seed_everything(seed)
            os.environ.pop("NEURO_HYPERPARAMS_PATH", None)
            train_df = df.iloc[tr].reset_index(drop=True)
            test_df = df.iloc[te].reset_index(drop=True)
            age = names = None
            if extra is not None:
                held = set(test_df["file_name"].astype(str))
                add = extra[~extra["file_name"].astype(str).isin(held)]
                train_df = pd.concat([train_df, add], ignore_index=True)
                age = train_df[SNAPSHOT_COLUMN].values.astype(int)
                names = train_df["file_name"].astype(str).values
            train_csv = os.path.join(work, "train%d.csv" % i)
            train_df.to_csv(train_csv, index=False)
            X_tr = train_df[feats].values.astype(float)
            X_te = test_df[feats].values.astype(float)
            y_tr = train_df[target].values.astype(float)
            y_te = test_df[target].values.astype(float)
            rec = {"fold": i, "n_train": len(tr), "n_test": len(te)}
            if extra is not None:
                rec["n_train_extra"] = len(train_df) - len(tr)

            if full:
                chosen = dict(chosen_full)
                rec.update(full_rec)
            else:
                chosen = select(train_df, train_csv, X_tr, y_tr, seed, i, rec)

            hp_cache = hp_cache_full if full else {}
            tune_csv, tune_seed = (full_csv, base_seed) if full else (train_csv, seed)

            def hp_for(arm):
                # twin arms share their base arm's hyperparameters, so the
                # comparison isolates the one thing the twin changes
                key = TWIN.get(arm, arm)
                if key not in hp_cache:
                    # PLR arms are tuned with the PLR network: the best width
                    # and learning rate differ once the inputs are embedded.
                    emb = {"NEURO_EMBED": "plr"} if arm in PLR_ARMS else {}
                    with _env(**emb):
                        hp_cache[key] = _tune(tune_csv, chosen[key], tune_trials,
                                              tune_seed, work,
                                              "%s%s" % (key, "full" if full else i))
                return hp_cache[key]

            for arm in [a for a in ANN_ARMS if a in arms]:
                n_seeds = n_ensemble if arm in ("all", "ga", "screen_only",
                                                "ga_robust", "ga_acc", "random_subset", "nncp")                     + PLR_ARMS + REFIT_ARMS + tuple(CAT_ARMS) else 1
                env = {"NEURO_HONEST_STOP": "0"} if arm == "all_legacy" else {}
                if arm in PLR_ARMS:
                    env["NEURO_EMBED"] = "plr"
                if arm in BAG_ARMS:
                    env["NEURO_BAG"] = "1"
                    n_seeds = n_bag
                if arm in REFIT_ARMS:
                    env["NEURO_REFIT"] = "1"
                # tune before the arm's environment applies: a scoring switch
                # (bagging, refit, legacy stopping) must not leak into tuning
                with _quiet(not verbose):
                    hp = hp_for(arm)
                with _env(**env), _quiet(not verbose):
                    m = _score_on_holdout(train_df, test_df, feats, chosen[arm],
                                          hp, seed=seed, n_seeds=n_seeds)
                preds[arm][te] = np.asarray(m["y_pred"], float).ravel()
                fold_r2[arm].append(float(m["r2"]))
                if arm in masks:
                    masks[arm].append(chosen[arm])
                    rec[arm + "_features"] = [f for f, b in zip(feats, chosen[arm]) if b]

            if set(TABPFN_ARMS) & set(arms):
                from src.tabpfn_model import predict_log, predict_raw
            if "tabpfn" in arms:
                p = predict_raw(X_tr, y_tr, X_te, seed=seed)
                preds["tabpfn"][te] = p
                fold_r2["tabpfn"].append(_r2(y_te, p))
            if "tabpfn_log" in arms:
                p = predict_log(X_tr, y_tr, X_te, seed=seed)
                preds["tabpfn_log"][te] = p
                fold_r2["tabpfn_log"].append(_r2(y_te, p))
            if "ga_tabpfn" in arms:
                cols = [j for j, b in enumerate(chosen["ga_tabpfn"]) if b]
                p = predict_raw(X_tr[:, cols], y_tr, X_te[:, cols], seed=seed)
                preds["ga_tabpfn"][te] = p
                fold_r2["ga_tabpfn"].append(_r2(y_te, p))
                masks["ga_tabpfn"].append(chosen["ga_tabpfn"])
                rec["ga_tabpfn_features"] = [f for f, b in zip(feats, chosen["ga_tabpfn"]) if b]
            if "xgb_ga" in arms:
                cols = [j for j, b in enumerate(chosen["ga_robust"]) if b]
                if full:
                    if "xgb_ga" not in xgb_full:
                        xgb_full["xgb_ga"] = _xgb_params(X_all[:, cols], y, xgb_trials, base_seed)
                    p = _xgb_fit(xgb_full["xgb_ga"], X_tr[:, cols], y_tr, X_te[:, cols], seed)
                else:
                    p = _xgb(X_tr[:, cols], y_tr, X_te[:, cols], xgb_trials, seed, age, names)
                preds["xgb_ga"][te] = p
                fold_r2["xgb_ga"].append(_r2(y_te, p))
            if "xgb" in arms:
                if full:
                    if "xgb" not in xgb_full:
                        xgb_full["xgb"] = _xgb_params(X_all, y, xgb_trials, base_seed)
                    p = _xgb_fit(xgb_full["xgb"], X_tr, y_tr, X_te, seed)
                else:
                    p = _xgb(X_tr, y_tr, X_te, xgb_trials, seed, age, names)
                preds["xgb"][te] = p
                fold_r2["xgb"].append(_r2(y_te, p))
            if "rf" in arms:
                p = _rf(X_tr, y_tr, X_te, seed)
                preds["rf"][te] = p
                fold_r2["rf"].append(_r2(y_te, p))
            if "persistence" in arms and has_persist:
                p = test_df["recent_commit_frequency"].values.astype(float)
                preds["persistence"][te] = p
                fold_r2["persistence"].append(_r2(y_te, p))

            rec["seconds"] = round(time.perf_counter() - fs, 1)
            rec["r2"] = {a: round(fold_r2[a][-1], 4) for a in arms if fold_r2[a]}
            folds.append(rec)
            print("  fold %d  %5.0fs  %s" % (i, rec["seconds"], "  ".join(
                "%s %+.3f" % (a, v) for a, v in rec["r2"].items())), flush=True)
            _write(output, csv_file, df, feats, arms, preds, fold_r2, masks,
                   folds, y, rank_score, t0, complete=False,
                   config=dict(n_outer=n_safe, ga_pop=ga_pop, ga_gens=ga_gens,
                               rga_pop=rga_pop, rga_gens=rga_gens,
                               rga_search_seeds=rga_search_seeds,
                               rga_playoff_seeds=rga_playoff_seeds,
                               rga_playoff_top=rga_playoff_top,
                               screen_keep=screen_keep, tune_trials=tune_trials,
                               xgb_trials=xgb_trials, n_ensemble=n_ensemble,
                               n_bag=n_bag, ga_acc_beta=ga_acc_beta,
                               base_seed=base_seed, loss=loss_name(),
                               extra_csv=extra_csv, selection=selection,
                               n_extra=0 if extra is None else len(extra),
                               input_transform=input_transform()))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        os.environ.pop("NEURO_HYPERPARAMS_PATH", None)

    out = json.load(open(output))
    out["complete"] = len(folds) == n_safe
    json.dump(out, open(output, "w"), indent=2)
    return out


def _write(output, csv_file, df, feats, arms, preds, fold_r2, masks, folds, y,
           rank_score, t0, complete, config):
    summary = {}
    for a in arms:
        ok = ~np.isnan(preds[a])
        if not ok.any():
            continue
        entry = {"r2_fold_mean": float(np.mean(fold_r2[a])),
                 "r2_pooled": _r2(y[ok], preds[a][ok]),
                 "mse": float(np.mean((preds[a][ok] - y[ok]) ** 2)),
                 "n_scored": int(ok.sum())}
        try:
            entry["ranking"] = rank_score(y[ok], preds[a][ok])
        except Exception as exc:          # ranking is secondary; never fail the run
            entry["ranking_error"] = str(exc)
        summary[a] = entry
    payload = {
        "dataset": csv_file, "n_rows": len(df), "n_features": len(feats),
        "features": feats, "arms": summary,
        "mean_n_selected": {a: float(np.mean([sum(m) for m in ms]))
                            for a, ms in masks.items() if ms},
        "jaccard": {a: _jaccard(ms) for a, ms in masks.items() if ms},
        "folds": folds, "config": config, "complete": complete,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "oof": {a: [None if np.isnan(v) else float(v) for v in preds[a]]
                for a in arms},
        "y": [float(v) for v in y],
    }
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    json.dump(payload, open(output, "w"), indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--arms", default=",".join(ANN_ARMS + BASELINE_ARMS))
    p.add_argument("--n-outer", type=int, default=5)
    p.add_argument("--ga-pop", type=int, default=12)
    p.add_argument("--ga-gens", type=int, default=8)
    p.add_argument("--rga-pop", type=int, default=12)
    p.add_argument("--rga-gens", type=int, default=8)
    p.add_argument("--rga-search-seeds", type=int, default=2)
    p.add_argument("--rga-playoff-seeds", type=int, default=3)
    p.add_argument("--rga-playoff-top", type=int, default=8)
    p.add_argument("--screen-keep", type=int, default=14)
    p.add_argument("--tune-trials", type=int, default=15)
    p.add_argument("--xgb-trials", type=int, default=25)
    p.add_argument("--n-ensemble", type=int, default=5)
    p.add_argument("--n-bag", type=int, default=15)
    p.add_argument("--ga-acc-beta", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED)
    p.add_argument("--extra-train", default=None,
                   help="CSV of older-snapshot rows (snapshot_age > 0), training only")
    p.add_argument("--selection", choices=("nested", "full"), default="nested",
                   help="full = select and tune once on all rows (NOT nested; optimistic)")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    run(a.dataset, a.output, [x.strip() for x in a.arms.split(",") if x.strip()],
        n_outer=a.n_outer, ga_pop=a.ga_pop, ga_gens=a.ga_gens,
        rga_pop=a.rga_pop, rga_gens=a.rga_gens,
        rga_search_seeds=a.rga_search_seeds,
        rga_playoff_seeds=a.rga_playoff_seeds, rga_playoff_top=a.rga_playoff_top,
        screen_keep=a.screen_keep, tune_trials=a.tune_trials,
        xgb_trials=a.xgb_trials, n_ensemble=a.n_ensemble, n_bag=a.n_bag,
        ga_acc_beta=a.ga_acc_beta,
        base_seed=a.seed, extra_csv=a.extra_train,
        selection=a.selection, verbose=a.verbose)


if __name__ == "__main__":
    main()
