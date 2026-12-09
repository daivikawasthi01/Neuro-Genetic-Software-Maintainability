"""Nested cross-validation: an out-of-sample estimate of the whole pipeline.

Why this exists
---------------
The headline comparison is not an out-of-sample result. The GA searches roughly
150 feature subsets, scoring each by 5-fold CV, and keeps the best; Optuna
searches 50 hyperparameter settings against the same CV score; and then that CV
score is reported. The reported number is a maximum over a large search, not an
estimate of generalisation error, and the comparison is unequal: the GA subset
was chosen to be good at exactly this measurement while the all-features
comparator was not.

The established result is that the bias this introduces is "often of comparable
magnitude to differences in performance between learning algorithms"
(Cawley & Talbot, JMLR 11:2079-2107, 2010), which is the same order as the
effect being reported here. See also Ambroise & McLachlan (PNAS 99(10), 2002),
whose conclusion is that cross-validation must cover the selection step, and
Hastie et al., ESL 2e, section 7.10.2.

What it does
------------
For each outer fold: hide it, run the entire GA and the hyperparameter search on
the remaining data only, refit, and score once on the hidden fold. The search
never sees the rows it is judged on.

Both arms get identical treatment. The GA arm selects features inside the fold;
the all-features arm uses every feature but is tuned inside the fold too, so the
comparison stays fair in the same way the non-nested one was made fair.

The gap between this and the non-nested number is reported as an output in its
own right: it quantifies the optimism of the usual protocol, which is a result
rather than a concession.

Cost: the search runs once per outer fold instead of once per repository. The
inner GA budget is deliberately smaller than the headline run's, since the inner
search only has to choose features, not produce the reported figure.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from src.ann_model import (SNAPSHOT_COLUMN, _train_fold, feature_columns,
                           honest_stopping, load_hyperparams, make_scaler,
                           stopping_split, stratify_bins)
from src.reproducibility import (DEFAULT_BASE_SEED, append_run_log,
                                 make_metadata, seed_everything, write_json)
from src.target import resolve as resolve_target


def _score_on_holdout(train_df, test_df, feature_cols, mask, hp, *,
                      log_transform=True, epochs=100, patience=15, seed=42,
                      n_seeds=1):
    """Fit on train_df, score once on test_df. No resampling, no selection.

    n_seeds > 1 trains that many networks from different initialisations and
    averages their predictions before scoring. The networks differ only in
    initialisation and batch order, so this averages away initialisation
    variance without touching the data or the fold -- the held-out rows are
    still scored exactly once. On these dataset sizes a single ANN's score
    moves noticeably with its seed, and that variance is not a property of the
    feature subset being compared.
    """
    cols = [c for c, b in zip(feature_cols, mask) if b] if mask else list(feature_cols)
    target = resolve_target(train_df)

    X_tr = train_df[cols].values.astype(np.float32)
    X_te = test_df[cols].values.astype(np.float32)
    y_tr = train_df[target].values.astype(np.float32)
    y_te = test_df[target].values.astype(np.float32)
    # multi-snapshot block: stopping rows come from the predicted snapshot only
    age = names = None
    if SNAPSHOT_COLUMN in train_df.columns and (train_df[SNAPSHOT_COLUMN] > 0).any():
        age = train_df[SNAPSHOT_COLUMN].values.astype(int)
        names = train_df["file_name"].astype(str).values

    # The held-out rows must never be the early-stopping set. They used to be:
    # the trainer stopped on them and reported its best epoch on them, so the
    # nested estimate was a maximum over epochs selected on the scored rows.
    # The stopping rows are now carved from the outer training block.
    #
    # Each ensemble member carves its own stopping rows (seeded by the member
    # seed), so no training row is withheld from every member and the members
    # differ in data as well as initialisation. Members are seeded seed,
    # seed+1, ... in every arm, so arms within a fold still stop on identical
    # rows member for member and the comparison stays exactly paired.
    def one(s):
        fit_rows, stop_rows = np.arange(len(y_tr)), None
        if honest_stopping():
            fit_rows, stop_rows = stopping_split(y_tr, s, age=age, names=names)
        if os.environ.get("NEURO_BAG", "0") == "1":
            # Bagging (Breiman 1996): each member fits a bootstrap resample of
            # its fitting rows. Small-sample networks are unstable learners,
            # the case bagging was designed for; the stopping rows stay
            # untouched, and the test rows are never resampled.
            fit_rows = np.random.default_rng(s).choice(fit_rows, size=len(fit_rows),
                                                       replace=True)
        scaler = make_scaler(len(fit_rows))
        X_fit = scaler.fit_transform(X_tr[fit_rows])
        X_te_s = scaler.transform(X_te)
        X_st = scaler.transform(X_tr[stop_rows]) if stop_rows is not None else None
        y_st = y_tr[stop_rows] if stop_rows is not None else None
        y_fit = y_tr[fit_rows]
        y_fit_model = np.log1p(y_fit) if log_transform else y_fit
        seed_everything(s)
        return _train_fold(
            X_fit, y_fit_model, X_te_s, y_te,
            epochs, hp.get("batch_size", 16), patience, log_transform,
            lr=hp["lr"], hidden1=hp["hidden1"], hidden2=hp["hidden2"],
            hidden3=hp.get("hidden3", 16), dropout=hp["dropout"],
            weight_decay=hp["weight_decay"], use_bn=hp.get("use_bn", True),
            return_metrics=True,
            X_stop=X_st, y_stop_original=y_st,
        )

    if n_seeds <= 1:
        return one(seed)

    runs = [one(seed + i) for i in range(n_seeds)]
    pred = np.mean([np.asarray(r["y_pred"], float).ravel() for r in runs], axis=0)
    y_true = np.asarray(runs[0]["y_true"], float).ravel()
    # Rescore the averaged prediction rather than averaging the per-run scores:
    # the mean of several R2 values is not the R2 of the mean prediction, and
    # it is the averaged prediction that the ensemble would actually serve.
    return {"mse": float(np.mean((pred - y_true) ** 2)),
            "mae": float(np.mean(np.abs(pred - y_true))),
            "r2": float(1.0 - np.sum((y_true - pred) ** 2)
                        / max(np.sum((y_true - y_true.mean()) ** 2), 1e-12)),
            "y_true": y_true, "y_pred": pred, "n_seeds": int(n_seeds)}


def _pooled_ranking(parts) -> dict:
    """Ranking measures over every row, pooled from the outer folds."""
    if not parts:
        return {}
    from src import ranking_metrics
    y_true = np.concatenate([np.asarray(t, float).ravel() for t, _ in parts])
    y_pred = np.concatenate([np.asarray(p, float).ravel() for _, p in parts])
    return ranking_metrics.score(y_true, y_pred)


def run_nested_cv(
    csv_file: str,
    *,
    n_outer: int = 5,
    ga_pop: int = 10,
    ga_generations: int = 6,
    tune_trials: int = 25,
    base_seed: int = DEFAULT_BASE_SEED,
    log_transform: bool = True,
    n_ensemble: int = 5,
    output_path: str = "data/results/nested_cv_results.json",
) -> dict:
    from src.genetic_algorithm import FeatureSelectionGA
    from src.tune import run_tuning

    df = pd.read_csv(csv_file)
    target = resolve_target(df)
    feature_cols = feature_columns(df)
    y = df[target].values.astype(float)
    bins = stratify_bins(y)

    # The outer fold count is capped the same way the inner protocol caps it, so
    # a repository with a tiny minority class does not silently get empty folds.
    n_safe = max(2, min(n_outer, int(np.bincount(bins).min())))
    if n_safe < n_outer:
        print(f"  [NESTED] outer folds {n_outer} -> {n_safe} "
              f"(smallest stratum has {int(np.bincount(bins).min())})")

    print(f"\n[NESTED CV] {csv_file}")
    print(f"  {len(df)} rows, {len(feature_cols)} features, target '{target}'")
    print(f"  {n_safe} outer folds; inner search pop={ga_pop} gens={ga_generations} "
          f"tune={tune_trials}\n")

    skf = StratifiedKFold(n_splits=n_safe, shuffle=True, random_state=base_seed)
    work = tempfile.mkdtemp(prefix="nested_")
    folds, t0 = [], time.perf_counter()
    # ga            the single best chromosome, as the pipeline has always used
    # ga_consensus  features the GA's whole search agreed on (src/consensus.py)
    # *_ensemble    the same subset, predictions averaged over several seeds
    ARMS = ("ga", "all_features", "ga_consensus", "ga_ensemble",
            "ga_consensus_ensemble", "all_features_ensemble")
    pooled = {a: [] for a in ARMS}

    try:
        for i, (tr_idx, te_idx) in enumerate(skf.split(df, bins), start=1):
            fold_t = time.perf_counter()
            train_df = df.iloc[tr_idx].reset_index(drop=True)
            test_df = df.iloc[te_idx].reset_index(drop=True)

            # The GA and the tuner both take a CSV path, so the outer-training
            # rows are materialised. Nothing from the held-out fold is written.
            train_csv = os.path.join(work, f"outer{i}_train.csv")
            train_df.to_csv(train_csv, index=False)

            seed_everything(base_seed + i)
            # Clear the previous fold's tuned hyperparameters before the GA
            # runs. Its fitness evaluations call load_hyperparams(), and the
            # path left set by fold i-1 points at settings tuned on rows that
            # include this fold's held-out set.
            os.environ.pop("NEURO_HYPERPARAMS_PATH", None)
            ga = FeatureSelectionGA(
                csv_file=train_csv, population_size=ga_pop,
                generations=ga_generations, base_seed=base_seed + i,
                checkpoint_path=os.path.join(work, f"ck{i}.json"),
                results_path=os.path.join(work, f"ga{i}.json"),
            )
            chromosome = list(ga.evolve()["chromosome"])

            # Read the whole search rather than only its argmax. The cache is
            # every chromosome the GA already paid to score, so this costs no
            # further fitness evaluations.
            from src import consensus as _consensus
            cons_chrom, cons_freq = _consensus.consensus_chromosome(
                getattr(ga, "evaluation_cache", {}) or {},
                len(feature_cols), fallback=chromosome)
            cons_chrom = list(cons_chrom)

            hp_path = os.path.join(work, f"hp{i}.json")
            run_tuning(train_csv, n_trials=tune_trials, base_seed=base_seed + i,
                       output_path=hp_path, feature_mask=chromosome)
            os.environ["NEURO_HYPERPARAMS_PATH"] = hp_path
            hp_ga = load_hyperparams()

            # The all-features arm is tuned inside the fold as well, so neither
            # arm carries hyperparameters fitted to data the other did not see.
            hp_all_path = os.path.join(work, f"hp{i}_all.json")
            run_tuning(train_csv, n_trials=tune_trials, base_seed=base_seed + i,
                       output_path=hp_all_path, feature_mask=None)
            os.environ["NEURO_HYPERPARAMS_PATH"] = hp_all_path
            hp_all = load_hyperparams()

            ga_metrics = _score_on_holdout(train_df, test_df, feature_cols,
                                           chromosome, hp_ga,
                                           log_transform=log_transform,
                                           seed=base_seed + i)
            all_metrics = _score_on_holdout(train_df, test_df, feature_cols,
                                            None, hp_all,
                                            log_transform=log_transform,
                                            seed=base_seed + i)

            # The consensus subset is tuned inside the fold like the others, so
            # no arm carries hyperparameters fitted to a different subset.
            hp_cons_path = os.path.join(work, f"hp{i}_cons.json")
            run_tuning(train_csv, n_trials=tune_trials, base_seed=base_seed + i,
                       output_path=hp_cons_path, feature_mask=cons_chrom)
            os.environ["NEURO_HYPERPARAMS_PATH"] = hp_cons_path
            hp_cons = load_hyperparams()

            extra = {
                "ga_consensus": (cons_chrom, hp_cons, 1),
                "ga_ensemble": (chromosome, hp_ga, n_ensemble),
                "ga_consensus_ensemble": (cons_chrom, hp_cons, n_ensemble),
                "all_features_ensemble": (None, hp_all, n_ensemble),
            }
            extra_metrics = {
                name: _score_on_holdout(train_df, test_df, feature_cols, m, h,
                                        log_transform=log_transform,
                                        seed=base_seed + i, n_seeds=s)
                for name, (m, h, s) in extra.items()
            }

            # The outer folds partition the dataset, so keeping each fold's
            # held-out predictions and concatenating them at the end yields a
            # genuine pooled out-of-fold vector over every row -- the only
            # vector on which a ranking measure means anything. Scoring each
            # small fold and averaging would not give the same number.
            pooled["ga"].append((ga_metrics["y_true"], ga_metrics["y_pred"]))
            pooled["all_features"].append((all_metrics["y_true"],
                                           all_metrics["y_pred"]))
            for name, m in extra_metrics.items():
                pooled[name].append((m["y_true"], m["y_pred"]))

            folds.append({
                "fold": i, "n_train": len(train_df), "n_test": len(test_df),
                "chromosome": [int(b) for b in chromosome],
                "n_selected": int(sum(chromosome)),
                "selected_features": [c for c, b in zip(feature_cols, chromosome) if b],
                # Strip the vectors: they are pooled above, and a payload that
                # carries raw arrays is not JSON-serialisable.
                "ga": {k: v for k, v in ga_metrics.items()
                       if k not in ("y_true", "y_pred")},
                "all_features": {k: v for k, v in all_metrics.items()
                                 if k not in ("y_true", "y_pred")},
                "consensus_chromosome": [int(b) for b in cons_chrom],
                "consensus_n_selected": int(sum(cons_chrom)),
                "consensus_features": [c for c, b in zip(feature_cols, cons_chrom) if b],
                "consensus_frequency": {c: round(float(v), 4)
                                        for c, v in zip(feature_cols, cons_freq)},
                **{name: {k: v for k, v in m.items()
                          if k not in ("y_true", "y_pred")}
                   for name, m in extra_metrics.items()},
                "seconds": round(time.perf_counter() - fold_t, 1),
            })
            print(f"  fold {i}/{n_safe}  best {sum(chromosome)} / consensus "
                  f"{sum(cons_chrom)} of {len(feature_cols)} feats  "
                  f"GA r2 {ga_metrics['r2']:+.3f} | all r2 {all_metrics['r2']:+.3f} | "
                  f"cons r2 {extra_metrics['ga_consensus']['r2']:+.3f} | "
                  f"cons+ens r2 {extra_metrics['ga_consensus_ensemble']['r2']:+.3f}  "
                  f"({folds[-1]['seconds']:.0f}s)", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        os.environ.pop("NEURO_HYPERPARAMS_PATH", None)

    def agg(arm, key):
        return float(np.mean([f[arm][key] for f in folds]))

    ga_mse, all_mse = agg("ga", "mse"), agg("all_features", "mse")
    improvement = (all_mse - ga_mse) / (all_mse + 1e-12) * 100

    # How often the outer folds agree on a feature. A subset that changes
    # completely between folds is a sample-dependent artifact and should not be
    # interpreted as "the metrics that matter" (Jiarpakdee et al., EMSE 25, 2020).
    counts = {}
    for f in folds:
        for name in f["selected_features"]:
            counts[name] = counts.get(name, 0) + 1
    always = sorted([n for n, c in counts.items() if c == len(folds)])
    def pairwise_jaccard(key):
        out = []
        for a in range(len(folds)):
            for b in range(a + 1, len(folds)):
                sa, sb = set(folds[a][key]), set(folds[b][key])
                if sa or sb:
                    out.append(len(sa & sb) / len(sa | sb))
        return out

    jaccard = pairwise_jaccard("selected_features")
    # The consensus subset should agree between folds far more than the single
    # best chromosome does; if it does not, reading the whole search has not
    # bought the stability it was meant to.
    cons_jaccard = pairwise_jaccard("consensus_features")

    payload = {
        "dataset": csv_file, "target": target,
        "n_outer_folds": len(folds), "n_rows": len(df),
        "n_features": len(feature_cols),
        **{arm: {k: agg(arm, k) for k in ("mse", "mae", "r2")}
           for arm in ARMS},
        "improvement_pct": improvement,
        "mean_n_selected": float(np.mean([f["n_selected"] for f in folds])),
        "features_selected_in_every_fold": always,
        "selection_frequency": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "mean_pairwise_jaccard": float(np.mean(jaccard)) if jaccard else None,
        "consensus_mean_pairwise_jaccard": (float(np.mean(cons_jaccard))
                                            if cons_jaccard else None),
        # Scored on the pooled out-of-fold predictions. These answer the
        # question the pipeline is actually for -- which files to look at
        # first -- and they separate arms that tie on squared error.
        "ranking": {arm: _pooled_ranking(pooled[arm]) for arm in ARMS},
        "mean_consensus_n_selected": float(np.mean(
            [f["consensus_n_selected"] for f in folds])),
        "folds": folds,
        "config": {"n_outer": n_safe, "ga_pop": ga_pop,
                   "ga_generations": ga_generations, "tune_trials": tune_trials,
                   "base_seed": base_seed},
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "metadata": make_metadata({
            "dataset": csv_file, "base_seed": base_seed,
            "protocol": "nested CV: GA and tuning inside each outer fold",
        }),
    }

    write_json(output_path, payload)
    append_run_log(
        "Nested CV", "src.nested_cv.run_nested_cv",
        {"dataset": csv_file, "n_outer": n_safe, "base_seed": base_seed},
        output_path, "Out-of-sample estimate with selection inside the folds.")

    print(f"\n  nested GA  mse {payload['ga']['mse']:9.4f}  r2 {payload['ga']['r2']:+.3f}")
    print(f"  nested all mse {payload['all_features']['mse']:9.4f}  "
          f"r2 {payload['all_features']['r2']:+.3f}")
    print(f"  improvement {improvement:+.2f}%   "
          f"mean {payload['mean_n_selected']:.1f} features kept")
    print(f"  subset stability (mean pairwise Jaccard): "
          f"{payload['mean_pairwise_jaccard']}")
    print(f"  elapsed {payload['elapsed_s'] / 60:.1f} min -> {output_path}")
    return payload


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-outer", type=int, default=5)
    p.add_argument("--ga-pop", type=int, default=10)
    p.add_argument("--ga-generations", type=int, default=6)
    p.add_argument("--tune-trials", type=int, default=25)
    p.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    p.add_argument("--n-ensemble", type=int, default=5,
                   help="networks averaged per ensemble arm (1 disables)")
    p.add_argument("--output", default=None)
    a = p.parse_args()
    stem = os.path.splitext(os.path.basename(a.dataset))[0]
    run_nested_cv(
        a.dataset, n_outer=a.n_outer, ga_pop=a.ga_pop,
        ga_generations=a.ga_generations, tune_trials=a.tune_trials,
        base_seed=a.base_seed, n_ensemble=a.n_ensemble,
        output_path=a.output or f"data/results/{stem}/nested_cv_results.json")
