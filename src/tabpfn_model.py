"""TabPFN as the neural predictor (round 7).

Why
---
A plain MLP trained from scratch on 100-400 rows loses to tree ensembles on
tabular data; that is the documented result (Grinsztajn et al., NeurIPS 2022;
McElfresh et al., NeurIPS 2023) and it is what rounds 1-6 measured. TabPFN v2
(Hollmann et al., Nature 637, 2025) is a transformer pretrained on millions of
synthetic tables that predicts by in-context learning -- no gradient training
on the target data, no hyperparameter search -- and on datasets of up to
10,000 rows it beat tuned gradient-boosted trees. It is the neural model with
published evidence of winning at this data size, so it replaces the MLP as the
predictor that the genetic algorithm selects features for.

Version 2 is used deliberately: its weights download without an account,
whereas 2.5 and later are gated behind a licence acceptance.

Target handling
---------------
predict_raw  fits the raw count and returns the predictive mean -- TabPFN's
             intended use; the mean is the squared-error optimum, and the
             model applies its own target transforms internally.
predict_log  fits log1p(count) and back-transforms with Duan's smearing,
             exactly as the tree baselines do (src/lab._duan_log_model).
"""
from __future__ import annotations

import os

import numpy as np

# Fewer ensemble members inside the GA's fitness, where it runs ~1,000 times
# per outer fold; the final scoring uses the version's default ("auto").
SEARCH_ESTIMATORS = int(os.environ.get("TABPFN_SEARCH_ESTIMATORS", "4"))


def regressor(seed: int = 0, n_estimators="auto"):
    # keep built models in memory between fits instead of reloading weights
    os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "2")
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device="auto", random_state=int(seed),
        n_estimators=n_estimators)


def predict_raw(X_tr, y_tr, X_te, seed: int = 0, n_estimators="auto"):
    model = regressor(seed, n_estimators).fit(np.asarray(X_tr, np.float32),
                                              np.asarray(y_tr, np.float32))
    return np.clip(np.asarray(model.predict(np.asarray(X_te, np.float32)), float),
                   0.0, None)


def predict_log(X_tr, y_tr, X_te, seed: int = 0, n_estimators="auto"):
    X_tr = np.asarray(X_tr, np.float32)
    y_log = np.log1p(np.clip(np.asarray(y_tr, float), 0, None))
    model = regressor(seed, n_estimators).fit(X_tr, y_log.astype(np.float32))
    smear = float(np.mean(np.exp(y_log - np.asarray(model.predict(X_tr), float))))
    pred = np.asarray(model.predict(np.asarray(X_te, np.float32)), float)
    return np.clip(np.exp(pred) * smear - 1.0, 0.0, None)


def cv_mse(csv_file: str, feature_mask=None, split_seed: int = 42,
           use_kfold: bool = True, n_folds: int = 5) -> float:
    """Mean validation MSE (raw scale) of TabPFN on `feature_mask`.

    Same splits as ann_model.train_and_evaluate_ann -- stratified k-fold on
    the binned target, snapshot-aware when the CSV carries snapshot_age -- so
    the GA's fitness means the same thing whichever learner is plugged in.
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split

    from src.ann_model import load_dataset, snapshot_aware, snapshot_meta, stratify_bins

    X, y, _, _ = load_dataset(csv_file)
    if feature_mask is not None:
        X = X[:, [i for i, v in enumerate(feature_mask) if v == 1]]
    if X.shape[1] == 0:
        return float(np.var(y)) * 10.0 + 1.0
    meta = snapshot_meta(csv_file)
    age, names = meta if meta is not None else (None, None)
    if use_kfold:
        cur = np.arange(len(y)) if age is None else np.flatnonzero(age == 0)
        bins = stratify_bins(y[cur])
        k = max(2, min(n_folds, int(np.bincount(bins).min())))
        everyone = np.arange(len(y))
        splits = [snapshot_aware(np.setdiff1d(everyone, cur[b]), cur[b], age, names)
                  for _, b in StratifiedKFold(k, shuffle=True,
                                              random_state=split_seed).split(cur, bins)]
    else:
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=split_seed)
        splits = [snapshot_aware(tr, va, age, names)]
    errs = []
    for tr, va in splits:
        p = predict_raw(X[tr], y[tr], X[va], seed=split_seed,
                        n_estimators=SEARCH_ESTIMATORS)
        errs.append(float(np.mean((p - y[va]) ** 2)))
    return float(np.mean(errs))
