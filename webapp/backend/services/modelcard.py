"""Cross-validated accuracy for the model card: GA-ANN against two references.

5-fold StratifiedKFold (shuffle, seed 42) over the training snapshot's rows,
stratified on src.ann_model.stratify_bins(y), as in src/lab.py. Three arms:

  ga_ann       the selected features and hyperparameters, fixed
  all_ann      all features left after the correlation filter
  persistence  last year's commit count as the prediction

Each ANN arm is scored by src.nested_cv._score_on_holdout (honest early
stopping on rows carved from the training fold), seeded base_seed + fold as
lab.py does. The selection and tuning ran once on all rows before this (the
thesis' non-nested protocol), so these numbers are optimistic; the backtest is
the honest check.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from services import present

ARM_LABEL = {"ga_ann": "GA-ANN (this model)", "all_ann": "All-features ANN",
             "persistence": "Last year's commits"}


def _cv_job(job):
    """One (arm, fold) evaluation. Module-level so a spawned worker can unpickle it."""
    arm, fold, train_df, test_df, feature_cols, mask, hp, seed, n_seeds = job
    from src.nested_cv import _score_on_holdout
    m = _score_on_holdout(train_df, test_df, feature_cols, mask, hp, seed=seed, n_seeds=n_seeds)
    return arm, fold, np.asarray(m["y_pred"], float).ravel()


def cross_validate(df, kept: list[str], mask: list[int], hp: dict, hp_all: dict, *,
                   target: str, n_seeds: int, n_folds: int = 5, seed: int = 42,
                   workers: int | None = None, progress=None) -> dict:
    from src.ann_model import stratify_bins
    from src.parallel import run_trials

    y = df[target].values.astype(float)
    bins = stratify_bins(y)
    n_safe = max(2, min(n_folds, int(np.bincount(bins).min())))
    skf = StratifiedKFold(n_splits=n_safe, shuffle=True, random_state=seed)
    cols = list(kept) + [target, "recent_commit_frequency"]
    splits = list(skf.split(df, bins))
    jobs = []
    for i, (tr, te) in enumerate(splits, start=1):
        tr_df = df.iloc[tr][cols].reset_index(drop=True)
        te_df = df.iloc[te][cols].reset_index(drop=True)
        jobs.append(("ga_ann", i, tr_df, te_df, list(kept), list(mask), hp, seed + i, n_seeds))
        jobs.append(("all_ann", i, tr_df, te_df, list(kept), None, hp_all, seed + i, n_seeds))
    if progress:
        progress("training %d networks over %d folds" % (len(jobs) * n_seeds, n_safe))
    results = run_trials(_cv_job, jobs, workers=workers)

    oof = {a: np.full(len(y), np.nan) for a in ARM_LABEL}
    fold_r2 = {a: [] for a in ARM_LABEL}
    for arm, fold, pred in results:
        te = splits[fold - 1][1]
        oof[arm][te] = pred
    for i, (_, te) in enumerate(splits, start=1):
        oof["persistence"][te] = df["recent_commit_frequency"].values[te].astype(float)
        for arm in ARM_LABEL:
            v = present.r2(y[te], oof[arm][te])
            fold_r2[arm].append(v)
    arms = []
    for arm, label in ARM_LABEL.items():
        valid = [v for v in fold_r2[arm] if v is not None]
        arms.append({"key": arm, "label": label,
                     "r2": float(np.mean(valid)) if valid else None,
                     "r2_pooled": present.r2(y, oof[arm]),
                     "spearman": present.spearman(y, oof[arm]),
                     "capture20": present.capture(y, oof[arm]),
                     "fold_r2": fold_r2[arm]})
    return {"n_folds": n_safe, "arms": arms, "oof": {a: oof[a].tolist() for a in oof},
            "protocol": "%d-fold stratified CV (shuffle, seed %d) on the training snapshot; "
                        "features and hyperparameters selected once on all training rows "
                        "(non-nested, as in the thesis)" % (n_safe, seed)}
