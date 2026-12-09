"""Classical feature-selection baselines, scored against the GA.

The evaluation so far compares GA selection against using every feature and
against random subsets of the same size. Neither is a feature-selection method,
so the comparison cannot say whether the GA is worth its cost: it fits roughly
150 networks per repository, where recursive elimination fits about as many as
there are features. A reviewer's first question is why not use the cheap method,
and the honest answer needs numbers.

Four selectors, chosen because they span the usual families:

  lasso   embedded  -- L1 regression, keeps features with non-zero coefficients
  rfe     wrapper   -- recursive elimination around a gradient-boosted estimator
  mi      filter    -- top-k by mutual information with the target
  boruta  ensemble  -- shadow-feature test against a random forest

Each returns a mask over exactly the columns ann_model.feature_columns reports,
so every arm is scored by the same ANN, the same five-fold protocol and the same
trial seeds as the GA. Only the selection step differs, which is the comparison
that matters.

Selection runs inside the evaluation loop's seed schedule but on the full
dataset, matching how the GA's chromosome is produced and then scored. That is
mildly optimistic for every method equally, so it does not favour one over
another; it is noted here because it is the kind of thing a reader should know.

Boruta is optional: it needs the `boruta` package, and is skipped with a note
rather than failing the run if it is missing.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from src.ann_model import feature_columns
from src.parallel import evaluate_jobs
from src.reproducibility import (
    DEFAULT_BASE_SEED,
    DEFAULT_N_TRIALS,
    append_run_log,
    make_metadata,
    seed_everything,
    trial_seed,
    write_json,
)
from src.target import resolve as resolve_target


def _xy(csv_file: str):
    df = pd.read_csv(csv_file)
    cols = feature_columns(df)
    X = df[cols].values.astype(float)
    y = df[resolve_target(df)].values.astype(float)
    # The ANN log-transforms the target during training; selectors are given the
    # same view so they are choosing for the problem the model actually solves.
    return X, np.log1p(y), cols


def _mask_from_names(names, cols):
    return [1 if c in set(names) else 0 for c in cols]


def _ensure_nonempty(mask, cols, scores=None):
    """A selector that keeps nothing would crash nn.Linear(0, h).

    Falls back to the single highest-scoring feature, or the first column when
    there are no scores, so the arm still reports a number instead of a gap.
    """
    if sum(mask):
        return mask
    idx = int(np.argmax(scores)) if scores is not None else 0
    out = [0] * len(cols)
    out[idx] = 1
    return out


def select_lasso(csv_file: str, seed: int) -> list:
    from sklearn.linear_model import LassoCV
    from sklearn.preprocessing import StandardScaler

    X, y, cols = _xy(csv_file)
    Xs = StandardScaler().fit_transform(X)
    model = LassoCV(cv=5, random_state=seed, max_iter=5000, n_jobs=1).fit(Xs, y)
    mask = [1 if abs(c) > 1e-8 else 0 for c in model.coef_]
    return _ensure_nonempty(mask, cols, np.abs(model.coef_))


def select_rfe(csv_file: str, seed: int, k: int | None = None) -> list:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.feature_selection import RFE

    X, y, cols = _xy(csv_file)
    # Half the feature space unless told otherwise, which is close to what the
    # GA typically keeps and avoids handing RFE a target it did not choose.
    k = k or max(1, len(cols) // 2)
    est = GradientBoostingRegressor(random_state=seed, n_estimators=100)
    sel = RFE(est, n_features_to_select=k, step=1).fit(X, y)
    return _ensure_nonempty([int(b) for b in sel.support_], cols)


def select_mutual_info(csv_file: str, seed: int, k: int | None = None) -> list:
    from sklearn.feature_selection import mutual_info_regression

    X, y, cols = _xy(csv_file)
    k = k or max(1, len(cols) // 2)
    scores = mutual_info_regression(X, y, random_state=seed)
    keep = set(np.argsort(scores)[::-1][:k].tolist())
    return _ensure_nonempty([1 if i in keep else 0 for i in range(len(cols))],
                            cols, scores)


def select_boruta(csv_file: str, seed: int) -> list | None:
    try:
        from boruta import BorutaPy
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        return None

    X, y, cols = _xy(csv_file)
    rf = RandomForestRegressor(n_jobs=1, max_depth=5, random_state=seed)
    sel = BorutaPy(rf, n_estimators="auto", random_state=seed, max_iter=40)
    sel.fit(X, y)
    # Tentative features count as kept: rejecting them would make Boruta
    # systematically more parsimonious than the others for reasons unrelated
    # to the signal.
    mask = [int(a or b) for a, b in zip(sel.support_, sel.support_weak_)]
    return _ensure_nonempty(mask, cols)


SELECTORS = {
    "lasso":  select_lasso,
    "rfe":    select_rfe,
    "mi":     select_mutual_info,
    "boruta": select_boruta,
}


def _summary(values):
    arr = np.asarray(values, dtype=float)
    return {"values": [float(v) for v in arr], "mean": float(arr.mean()),
            "std": float(arr.std()), "min": float(arr.min()),
            "max": float(arr.max())}


def run_fs_baselines(
    csv_file: str,
    *,
    n_trials: int = DEFAULT_N_TRIALS,
    base_seed: int = DEFAULT_BASE_SEED,
    log_transform: bool = True,
    output_path: str = "data/results/fs_baseline_results.json",
) -> dict:
    """Score every classical selector on the same protocol as the GA."""
    import time

    seed_everything(base_seed)
    df = pd.read_csv(csv_file)
    cols = feature_columns(df)
    seeds = [trial_seed(base_seed, i) for i in range(n_trials)]

    print(f"\n[FS-BASELINES] {len(SELECTORS)} selectors x {n_trials} trials")
    print(f"  Dataset: {csv_file}  ({len(cols)} candidate features)")

    results = {}
    for name, fn in SELECTORS.items():
        t0 = time.perf_counter()
        try:
            mask = fn(csv_file, base_seed)
        except Exception as exc:                        # noqa: BLE001
            print(f"  {name:8s} FAILED: {exc}")
            results[name] = {"error": str(exc)}
            continue
        if mask is None:
            print(f"  {name:8s} skipped (package not installed)")
            results[name] = {"skipped": "package not installed"}
            continue

        select_s = time.perf_counter() - t0
        chosen = [c for c, b in zip(cols, mask) if b]
        scored = evaluate_jobs(csv_file, [(mask, sd) for sd in seeds],
                               log_transform=log_transform, return_metrics=True)
        results[name] = {
            "n_selected": int(sum(mask)),
            "n_total": len(cols),
            "selected_features": chosen,
            "mask": [int(b) for b in mask],
            # Selection cost is the whole point of the comparison: the GA fits
            # roughly population x generations networks to get its chromosome.
            "selection_seconds": round(select_s, 2),
            "mse": _summary([s["mse"] for s in scored]),
            "mae": _summary([s["mae"] for s in scored]),
            "r2":  _summary([s["r2"]  for s in scored]),
        }
        r = results[name]
        print(f"  {name:8s} {r['n_selected']:2d}/{len(cols)} feats  "
              f"MSE {r['mse']['mean']:9.4f}  R2 {r['r2']['mean']:+.3f}  "
              f"select {select_s:6.1f}s")

    payload = {
        "results": results,
        "n_trials": n_trials,
        "base_seed": base_seed,
        "trial_seeds": seeds,
        "metadata": make_metadata({
            "dataset": csv_file, "n_trials": n_trials, "base_seed": base_seed,
            "protocol": "5-fold stratified CV, identical to GA evaluation",
        }),
    }
    write_json(output_path, payload)
    append_run_log(
        "FS-baselines", "src.fs_baselines.run_fs_baselines",
        {"dataset": csv_file, "n_trials": n_trials, "base_seed": base_seed},
        output_path, "Classical feature-selection baselines scored against GA.",
    )
    print(f"  Saved to: {output_path}")
    return payload


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS)
    p.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    p.add_argument("--output", default=None)
    a = p.parse_args()
    out = a.output or os.path.join(
        "data/results", os.path.splitext(os.path.basename(a.dataset))[0],
        "fs_baseline_results.json")
    run_fs_baselines(a.dataset, n_trials=a.n_trials, base_seed=a.base_seed,
                     output_path=out)
