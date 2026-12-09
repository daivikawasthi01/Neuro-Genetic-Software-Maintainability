"""
target.py — which column the pipeline is predicting.

Datasets carry two targets, both counted over the same post-snapshot window:

  target_bug_fixes          commits whose subject matches a defect keyword
  target_maintenance_effort every commit that touched the file

They answer different questions and neither is strictly better. Keyword
matching is the proxy the literature uses and the one the paper reports, but it
depends on commit-message wording and is unreliable in roughly a third of cases
(Herzig et al.). Counting every commit measures the attention a file actually
demanded and needs no wording assumption, but it is partly inertia: a busy file
stays busy. Keeping both lets the same run be repeated against the other target
to show a conclusion does not rest on that choice.

Selection goes through the NEURO_TARGET environment variable rather than a
function argument because the evaluation stages fan out through
ProcessPoolExecutor (see parallel.py). Environment variables are inherited by
those workers; a parameter would have to be threaded through every call site
and would silently revert to the default anywhere one was missed.

target_bug_proneness is the legacy name. It once held bug-fix counts and later
held maintenance effort, so its meaning depends on when the file was mined.
It is accepted for datasets mined before the split, and resolution prefers a
correctly named column whenever one is present.
"""

import os

ENV_VAR = 'NEURO_TARGET'

BUG_FIXES          = 'target_bug_fixes'
MAINTENANCE_EFFORT = 'target_maintenance_effort'
LEGACY             = 'target_bug_proneness'

# Every name that may appear as a target, so feature selection can exclude all
# of them. Leaving the inactive target in the frame would feed it to the model
# as an input and leak the label.
ALL_TARGET_COLUMNS = (BUG_FIXES, MAINTENANCE_EFFORT, LEGACY)

# Maintenance effort is the default on measured grounds, not preference. Run
# head-to-head on scrapy under an identical protocol, the keyword target gave
# +0.40% (p = 0.729, d = 0.121, R2 0.397) against +11.94% (p = 0.000002,
# d = 1.794, R2 0.659) for maintenance effort. With 65% zeros and a variance of
# 1.59 the keyword target leaves too little signal to separate feature-selection
# strategies at all: GA, all-features and XGBoost land within 0.7% of each other.
DEFAULT = MAINTENANCE_EFFORT


def requested() -> str:
    """The target asked for, without checking that a dataset provides it."""
    return os.environ.get(ENV_VAR) or DEFAULT


def resolve(df) -> str:
    """Return the target column to use for *df*.

    Raises if the requested target is absent and no fallback applies, rather
    than quietly training on a different target than the caller asked for.
    """
    want    = requested()
    columns = set(df.columns)

    if want in columns:
        return want

    # A dataset mined before the targets were split carries only the legacy
    # column. Accept it, since that is the only thing it can mean.
    if LEGACY in columns and not (columns & {BUG_FIXES, MAINTENANCE_EFFORT}):
        return LEGACY

    available = sorted(columns & set(ALL_TARGET_COLUMNS))
    raise KeyError(
        f"target {want!r} is not in this dataset; it has {available}. "
        f"Re-mine it, or set {ENV_VAR} to one of those."
    )
