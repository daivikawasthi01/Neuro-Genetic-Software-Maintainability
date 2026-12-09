"""Row-wise constructed features: a larger pool for the GA to choose from.

Why
---
With 25 mostly informative features there is little for selection to remove,
and a GA cannot beat all-features by much when all-features is already a good
set. Neural networks are, however, hurt by uninformative inputs in a way trees
are not (Grinsztajn et al., NeurIPS 2022; arXiv 2311.05877). A larger pool of
candidate features -- some useful, some not -- is the regime where selection
in front of an MLP should pay: the useful constructions can raise the ceiling,
and the network trained on everything has to cope with the rest.

The constructions are standard process-metric forms: rates (per day of file
age), recency shares (recent activity over all-time activity), per-commit
normalisations, and a few interactions between change activity and structure.

Leakage
-------
Every column here is a function of one row's own pre-snapshot features, so
constructing them before the outer split leaks nothing: no statistic is
computed across rows. The target, loc and recent_commit_frequency are never
used as inputs to a construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "fc_"


def _col(df, name):
    return df[name].astype(float) if name in df.columns else None


def construct(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with constructed columns (prefixed fc_) appended."""
    out = df.copy()
    c = {n: _col(df, n) for n in (
        "code_churn", "code_age_days", "commit_frequency", "recent_churn",
        "recent_author_count", "author_count", "days_since_last_change",
        "co_change_degree", "past_bug_fix_count", "avg_cyclomatic_complexity",
        "number_of_methods_per_class", "change_entropy", "halstead_volume")}

    def put(name, value):
        if value is not None:
            out[PREFIX + name] = np.asarray(value, dtype=float)

    def ratio(a, b):
        if c[a] is None or c[b] is None:
            return None
        return c[a] / (c[b] + 1.0)

    def inter(a, b):
        if c[a] is None or c[b] is None:
            return None
        return c[a] * np.log1p(c[b].clip(lower=0))

    put("churn_rate", ratio("code_churn", "code_age_days"))
    put("commit_rate", ratio("commit_frequency", "code_age_days"))
    put("bug_rate", ratio("past_bug_fix_count", "code_age_days"))
    put("recent_churn_share", ratio("recent_churn", "code_churn"))
    put("recent_author_share", ratio("recent_author_count", "author_count"))
    put("staleness", ratio("days_since_last_change", "code_age_days"))
    put("heat", ratio("recent_churn", "days_since_last_change"))
    put("recency_weighted_commits", ratio("commit_frequency", "days_since_last_change"))
    put("cochange_per_commit", ratio("co_change_degree", "commit_frequency"))
    put("churn_per_commit", ratio("code_churn", "commit_frequency"))
    put("volume_per_method", ratio("halstead_volume", "number_of_methods_per_class"))
    put("complexity_x_churn", inter("avg_cyclomatic_complexity", "code_churn"))
    put("methods_x_commits", inter("number_of_methods_per_class", "commit_frequency"))
    put("entropy_x_commits", inter("change_entropy", "commit_frequency"))
    put("authors_x_recent_churn", inter("author_count", "recent_churn"))
    return out
