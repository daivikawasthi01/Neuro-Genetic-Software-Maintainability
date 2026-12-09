"""The ranking measures must behave like measures, not like noise.

Each test pins a property that would silently break a reported number if it
regressed: that a random ordering scores at chance, that a perfect ordering
scores at its ceiling, that a degenerate repository reports NaN instead of a
flattering default, and that the whole chain from the trainer's widened
return dict through to a score stays intact.
"""

import numpy as np
import pytest

from src import ranking_metrics as rm


def _zero_inflated(n=300, zero_rate=0.8, seed=0):
    """A target shaped like the real ones: mostly zeros, heavy right tail."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < zero_rate, 0, rng.poisson(6, n)).astype(float)


def test_perfect_ordering_hits_the_ceiling():
    y = _zero_inflated()
    s = rm.score(y, y)
    assert s["spearman"] == pytest.approx(1.0)
    assert s["ndcg_at_20"] == pytest.approx(1.0)
    assert s["auc"] == pytest.approx(1.0)


def test_random_ordering_scores_at_chance():
    y = _zero_inflated()
    noise = np.random.default_rng(1).normal(size=len(y))
    s = rm.score(y, noise)
    assert abs(s["spearman"]) < 0.15
    assert abs(s["auc"] - 0.5) < 0.10
    # A random order catches roughly `effort` of the change, by definition.
    assert abs(s["recall_at_20_pct_effort"] - 0.20) < 0.12


def test_reversed_ordering_is_worse_than_chance():
    y = _zero_inflated()
    s = rm.score(y, -y)
    assert s["spearman"] == pytest.approx(-1.0)
    assert s["auc"] < 0.1


def test_degenerate_targets_report_nan_not_a_default():
    # An all-zero target has no ordering to recover. Reporting 0.2 for
    # precision@20 there (which an unguarded top-k would) is a fabricated
    # number, and it would be averaged into a corpus mean.
    s = rm.score(np.zeros(50), np.random.default_rng(2).normal(size=50))
    for key in ("spearman", "precision_at_20", "ndcg_at_20", "auc", "mcc"):
        assert np.isnan(s[key]), key


def test_precision_at_k_is_undefined_when_k_covers_everything():
    y = _zero_inflated(n=15)
    assert np.isnan(rm.precision_at_k(y, y, k=20))


def test_auc_can_flatter_where_mcc_does_not():
    # The reason both are reported. A model that orders the positives well but
    # whose thresholded decision is near-useless shows a high AUC and a low
    # MCC; reporting AUC alone would hide that.
    rng = np.random.default_rng(3)
    y = np.zeros(400)
    y[:8] = rng.poisson(10, 8) + 1
    pred = rng.normal(size=400)
    pred[:8] += 3.0
    s = rm.classification_scores(y, pred)
    assert s["auc"] > 0.9
    assert s["mcc"] < s["auc"]


def test_pooling_differs_from_averaging_per_fold():
    """Why the module insists on pooled predictions.

    Scoring each fold and averaging is a different quantity from scoring the
    pooled vector. If these ever coincide the test is wrong, not the code.
    """
    y = _zero_inflated(n=200, seed=4)
    pred = y + np.random.default_rng(5).normal(0, 2.0, size=len(y))
    pooled = rm.spearman(y, pred)
    per_fold = np.mean([rm.spearman(y[i::5], pred[i::5]) for i in range(5)])
    assert pooled != pytest.approx(per_fold, abs=1e-6)


def test_score_from_metrics_rejects_a_dict_without_predictions():
    with pytest.raises(KeyError):
        rm.score_from_metrics({"mse": 1.0, "mae": 0.5, "r2": 0.3})


def test_score_from_metrics_keeps_scalars_and_drops_vectors():
    y = _zero_inflated(n=120, seed=6)
    out = rm.score_from_metrics(
        {"mse": 1.0, "mae": 0.5, "r2": 0.3, "y_true": y, "y_pred": y})
    assert out["mse"] == 1.0 and out["r2"] == 0.3
    assert "y_true" not in out and "y_pred" not in out
    # The result has to survive json.dump; that is its whole purpose.
    import json
    json.dumps(out)
