"""In-fold feature screening: shrink the space the GA has to search.

Why
---
Nested training folds hold roughly 90 to 480 rows, and the GA searches masks
over 25 features: 2^25, about 33 million subsets. Against a sample that small,
a wrapper search will find a subset that fits the noise of the training rows,
and the measured optimism bears that out (inner R2 0.673 against outer 0.573
across the source-only corpus). Loughrey and Cunningham's result on wrapper
selection -- "the harder you try the worse it gets" -- is this effect.

Screening first, with a cheap and stable ranking, cuts the space to 2^m before
the expensive search starts. Ranking features with a random forest and dropping
the least informative is the recipe from TabPFN's robustness study, where an MLP
*improved* once the least informative features were removed; MLPs overfit
uninformative inputs more than tree ensembles do (arXiv 2311.05877), which is
why a neural learner benefits from this step in particular.

The one rule
------------
Screening must run on the outer training rows only, after the outer split. Run
it on the whole dataset and the held-out rows have chosen the feature space,
which is the leak nested cross-validation exists to remove.
"""

from __future__ import annotations

import numpy as np


def screen(X, y, names: list, keep: int, seed: int = 42) -> tuple:
    """Rank features on training rows; return (kept_names, scores).

    The score is the mean of two ranks -- random-forest impurity importance and
    mutual information, both against log1p(y) -- so that neither method's
    particular bias decides alone. Higher is better. `kept_names` preserves the
    original column order.
    """
    from scipy.stats import rankdata
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import mutual_info_regression

    X = np.asarray(X, dtype=float)
    y_log = np.log1p(np.clip(np.asarray(y, dtype=float), 0.0, None))
    keep = max(1, min(int(keep), X.shape[1]))

    forest = RandomForestRegressor(n_estimators=500, min_samples_leaf=3,
                                   max_features=0.5, random_state=seed,
                                   n_jobs=-1)
    forest.fit(X, y_log)
    mi = mutual_info_regression(X, y_log, random_state=seed)

    score = (rankdata(forest.feature_importances_) + rankdata(mi)) / 2.0
    order = np.argsort(-score, kind="stable")
    kept = sorted(int(i) for i in order[:keep])
    return [names[i] for i in kept], {n: float(s) for n, s in zip(names, score)}
