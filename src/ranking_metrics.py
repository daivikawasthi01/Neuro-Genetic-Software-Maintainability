"""Measures for the task as it is actually used: prioritisation.

The pipeline is scored with MSE and R2 on a count that is 38-95% zeros. That is
the wrong instrument twice over. Squared error on a zero-inflated count is
dominated by whether the model lands near zero on the zero mass, and R2's
denominator on the sparsest repositories is a handful of outlier files, so it
swings for reasons unrelated to model quality.

What anyone would do with this model is rank files and look at the top of the
list. These measures score that directly, and they routinely separate methods
that tie on squared error.

Everything here takes a prediction vector, so it costs nothing to compute --
no retraining, no extra folds. The one rule that matters is that the vector
must be the pooled out-of-fold prediction for the whole dataset, not a per-fold
average: an AUC averaged over five small folds is not the AUC of the pooled
ranking, and on sparse data the two differ.

AUC is reported with MCC and average precision, never alone. On a repository
that is 95% zeros, AUC flatters: retrofit reaches 0.882 while its MCC is
-0.013, meaning the ordering is usable but a thresholded decision is not.
"""

from __future__ import annotations

import numpy as np


def _rank_desc(v):
    """Indices that sort v from largest to smallest."""
    return np.argsort(-np.asarray(v, dtype=float), kind="stable")


def spearman(y_true, y_pred) -> float:
    """Rank correlation over the whole list. Robust to the skew and zeros.

    Tie-corrected, which matters here: with most of the target at zero the
    ground truth contains very large tied blocks.
    """
    from scipy import stats
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def precision_at_k(y_true, y_pred, k: int = 20) -> float:
    """Share of the top k predicted files that are genuinely high-change.

    'Genuinely high-change' is the top k of the true ordering, so this asks
    how much of the real worklist the model's worklist recovers.
    """
    y_true = np.asarray(y_true, float)
    # k >= n makes the measure trivially 1.0, and a constant truth vector has
    # no "top k" to recover. Neither is a score; report neither.
    if k >= len(y_true) or np.std(y_true) == 0:
        return float("nan")
    truth = set(_rank_desc(y_true)[:k].tolist())
    picked = _rank_desc(y_pred)[:k]
    return float(sum(1 for i in picked if i in truth) / k)


def recall_at_effort(y_true, y_pred, effort: float = 0.20) -> float:
    """Share of all post-snapshot change captured in the top `effort` of files.

    The effort-aware question: inspect this fraction of the codebase, how much
    of the actual change do you catch? A random ordering scores about `effort`.
    """
    y_true = np.asarray(y_true, float)
    total = y_true.sum()
    if total <= 0:
        return float("nan")
    k = max(1, int(round(effort * len(y_true))))
    return float(y_true[_rank_desc(y_pred)[:k]].sum() / total)


def ndcg_at_k(y_true, y_pred, k: int = 20) -> float:
    """Discounted gain, graded by how much each file actually changed.

    Better suited than precision@k to a graded target: a file with 40 commits
    should count for more than one with a single commit, and precision@k
    treats them identically.
    """
    y_true = np.asarray(y_true, float)
    if k >= len(y_true) or y_true.sum() <= 0 or np.std(y_true) == 0:
        return float("nan")
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    gain = np.log1p(y_true)                      # damp the heavy tail
    dcg = float((gain[_rank_desc(y_pred)[:k]] * disc).sum())
    idcg = float((np.sort(gain)[::-1][:k] * disc).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def classification_scores(y_true_counts, y_pred, quantile: float = 0.80) -> dict:
    """Score the ranking as the top-quintile decision it is used for.

    The label is the top (1 - quantile) of files by true change, taken within
    this repository so it is scale-free -- counts are not comparable between
    repositories whose variance spans three orders of magnitude.
    """
    from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                                 roc_auc_score)
    y_true_counts = np.asarray(y_true_counts, float)
    y_pred = np.asarray(y_pred, float)
    label = (y_true_counts > np.quantile(y_true_counts, quantile)).astype(int)
    out = {"positive_rate": float(label.mean())}
    if label.sum() < 2 or label.sum() == len(label):
        return {**out, "auc": float("nan"), "mcc": float("nan"),
                "average_precision": float("nan")}
    # Threshold the prediction at the same quantile so MCC scores a decision
    # the model could actually make, rather than an arbitrary 0.5 cut on a
    # count-scale output.
    decision = (y_pred > np.quantile(y_pred, quantile)).astype(int)
    out.update({
        "auc": float(roc_auc_score(label, y_pred)),
        "mcc": float(matthews_corrcoef(label, decision)),
        "average_precision": float(average_precision_score(label, y_pred)),
    })
    return out


def score(y_true, y_pred, *, k: int = 20, effort: float = 0.20) -> dict:
    """Every ranking measure for one pooled out-of-fold prediction vector."""
    out = {
        "spearman": spearman(y_true, y_pred),
        "precision_at_%d" % k: precision_at_k(y_true, y_pred, k),
        "ndcg_at_%d" % k: ndcg_at_k(y_true, y_pred, k),
        "recall_at_%d_pct_effort" % int(effort * 100):
            recall_at_effort(y_true, y_pred, effort),
    }
    out.update(classification_scores(y_true, y_pred))
    return out


def score_from_metrics(metrics: dict, **kwargs) -> dict:
    """Score the dict train_and_evaluate_ann returns with return_metrics=True.

    Returns the scalars unchanged plus the ranking measures, and drops the
    prediction vectors so the result is JSON-serialisable.
    """
    if "y_true" not in metrics or "y_pred" not in metrics:
        raise KeyError("metrics carries no predictions; call with return_metrics=True "
                       "on a version of ann_model that returns y_true/y_pred")
    out = {k: v for k, v in metrics.items() if k not in ("y_true", "y_pred")}
    out.update(score(metrics["y_true"], metrics["y_pred"], **kwargs))
    return out
