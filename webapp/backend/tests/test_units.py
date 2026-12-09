"""Fast unit tests: Shapley exactness, bands, preprocessing, URL validation."""
import numpy as np
import pandas as pd
import pytest


def _f_nonlinear(w):
    def f(X):
        X = np.asarray(X, dtype=float)
        return np.tanh(X @ w) + 0.3 * X[..., 0] * X[..., 1]
    return f


def test_shapley_exact_matches_bruteforce():
    from services.shapley import ShapPlan, exact_shapley_bruteforce
    rng = np.random.default_rng(0)
    f = _f_nonlinear(rng.normal(size=4))
    X = rng.normal(size=(5, 4))
    base = np.zeros(4)
    plan = ShapPlan(X, base, budget=10_000)
    assert plan.method == "exact"
    phi, f0 = plan.values(f(X), f(plan.rows()))
    for i in range(5):
        np.testing.assert_allclose(phi[i], exact_shapley_bruteforce(f, X[i], base), atol=1e-5)
        assert abs(f0 + phi[i].sum() - f(X[i])) < 1e-5


def test_shapley_sampled_telescopes():
    from services.shapley import ShapPlan
    rng = np.random.default_rng(1)
    w = rng.normal(size=6)
    X = rng.normal(size=(50, 6))
    plan = ShapPlan(X, np.zeros(6), budget=2000)
    assert plan.method == "sampled" and plan.n_rows <= 2000
    phi, f0 = plan.values(X @ w, plan.rows() @ w)
    np.testing.assert_allclose(f0 + phi.sum(axis=1), X @ w, atol=1e-4)
    np.testing.assert_allclose(phi, X * w, atol=1e-4)   # linear model: exact even when sampled


def test_bands_and_trust():
    from services.present import rank_files, trust_grade
    r = rank_files(np.arange(100, 0, -1))
    assert r["band"][:5] == ["critical"] * 5 and r["band"][5:20] == ["high"] * 15
    assert r["band"][20:50] == ["moderate"] * 30 and r["band"][50] == "low"
    good = {"spearman": 0.7, "capture20": 0.6}
    assert trust_grade(good, {"capture20": 0.5}, "cv")["grade"] == "B"   # CV capped at B
    assert trust_grade(good, {"capture20": 0.5}, "backtest")["grade"] == "A"


def test_prep_fit_apply():
    from services.features import ORIG19
    from services.prep import Prep
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((50, 19)), columns=ORIG19)
    df["halstead_effort"] = df["halstead_volume"] * 3          # |r| = 1: dropped
    df["loc"], df["recent_commit_frequency"] = 10, 1
    df["target_maintenance_effort"] = rng.integers(0, 5, 50)
    p = Prep.fit(df)
    assert "halstead_effort" not in p.kept and len(p.kept) == 18
    out = p.apply(pd.concat([df, df.assign(code_churn=1e9)]))
    assert out["code_churn"].max() <= p.caps["code_churn"]
    assert out["raw_code_churn"].max() == 1e9


def test_url_validation():
    from services.github import PreflightError, parse_url
    assert parse_url("https://github.com/pandas-dev/pandas") == ("pandas-dev", "pandas")
    assert parse_url("https://github.com/a/b.git/") == ("a", "b")
    for bad in ("https://gitlab.com/a/b", "https://github.com/a",
                "https://github.com/a/b/tree/x", ""):
        with pytest.raises(PreflightError):
            parse_url(bad)
