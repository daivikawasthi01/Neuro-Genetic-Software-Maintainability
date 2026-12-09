"""Process metrics computed from the commit history already in memory.

Why these exist
---------------
The ablation is lopsided. Across the corpus, evolutionary metrics alone reach
R2 0.438, structural 0.274, textual 0.140, and all eighteen together 0.464 --
so six process features do most of the work and the twelve product features add
0.026 between them. The dimension that carries the signal is the one with the
fewest features in it.

Three of the existing six are also weaker than they look:

  code_age_days   measures the age of the file's *oldest* commit, so nothing in
                  the feature set expresses recency at all. README.md:424
                  already lists days_since_last_change as though it existed.
  code_churn      is summed over all history, so it is confounded with age: an
                  old quiet file and a young busy one can look identical.
  bug_fix_ratio   is a ratio, and the raw count it is derived from is computed
                  in data_collector and then discarded.

Everything here is arithmetic over records the history walk already parsed --
committed_at, author_email, insertions, deletions, sha -- so a whole repository
costs one `git log`, not a re-mine. Only `loc` touches the object database, and
it reads a blob without parsing it.

Definitions follow the established ones where they exist: change entropy is
Hassan (ICSE 2009), ownership is the Bird et al. family, and the windowed
variants mirror how `recent_commit_frequency` is already defined in
data_collector so that the pair is comparable.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime

# Computed here, consumed as model features. `loc` is deliberately absent: it
# is a size control and a baseline (rank-by-size), not a predictor, and letting
# the search use it would re-introduce exactly the size confound the analysis
# is meant to test for.
PROCESS_FEATURES = [
    "days_since_last_change",
    "recent_churn",
    "recent_author_count",
    "ownership_ratio",
    "change_entropy",
    "co_change_degree",
    "past_bug_fix_count",
    "mean_commit_interval",
]


def _entropy(counts) -> float:
    """Shannon entropy of a distribution, normalised to [0, 1].

    Normalising by log(n) makes the value comparable between files whose
    histories differ in length; without it entropy just tracks commit count,
    which `commit_frequency` already carries.
    """
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    # A perfectly uniform distribution lands a few ULPs above 1.0, so clamp:
    # the column is documented as a share and should not need a tolerance.
    return float(min(1.0, h / math.log(len(counts))))


def build_sha_to_paths(by_path: dict) -> dict:
    """Invert the path-keyed index into commit -> files touched.

    The history walk covers the whole repository, so this is a pure in-memory
    transform and needs no further git calls. It is what makes co-change
    computable at all.
    """
    out: dict[str, set] = {}
    for path, records in by_path.items():
        for r in records:
            out.setdefault(r.sha, set()).add(path)
    return out


def compute(past_commits, *, snapshot_date: datetime, window_start: datetime,
            bug_keywords, sha_to_paths: dict | None = None,
            file_rel_path: str | None = None) -> dict:
    """Process metrics for one file.

    past_commits are this file's pre-snapshot records, newest first (the order
    RepositoryHistoryIndex already sorts them into). window_start is the start
    of the matched pre-snapshot window, defined the same way
    data_collector defines it for recent_commit_frequency.
    """
    out = {name: 0.0 for name in PROCESS_FEATURES}
    if not past_commits:
        return out

    newest, oldest = past_commits[0], past_commits[-1]
    recent = [c for c in past_commits if c.committed_at >= window_start]

    # Recency. The existing code_age_days uses `oldest`, so this is a genuinely
    # different signal rather than a rescaling of it.
    out["days_since_last_change"] = float(max(0, (snapshot_date - newest.committed_at).days))

    # Windowed churn, so the value is not confounded with how old the file is.
    out["recent_churn"] = float(sum(c.insertions + c.deletions for c in recent))

    # Windowed author count, against the all-time author_count already present.
    out["recent_author_count"] = float(len({c.author_email for c in recent}))

    # Ownership: the top contributor's share. Caveat worth knowing -- identity
    # is the author email only, so one person using several addresses is
    # counted as several contributors and ownership is understated.
    authors = Counter(c.author_email for c in past_commits)
    out["ownership_ratio"] = float(authors.most_common(1)[0][1] / len(past_commits))

    # Change entropy over time: a file touched steadily across many months is a
    # different kind of risk from one touched the same number of times in a
    # single burst.
    months = Counter((c.committed_at.year, c.committed_at.month) for c in past_commits)
    out["change_entropy"] = _entropy(list(months.values()))

    # Co-change: how many distinct other files moved in the same commits.
    if sha_to_paths is not None and file_rel_path is not None:
        partners: set = set()
        for c in past_commits:
            partners |= sha_to_paths.get(c.sha, set())
        partners.discard(file_rel_path)
        out["co_change_degree"] = float(len(partners))

    # The count behind bug_fix_ratio, which is otherwise thrown away. A file
    # with 2 fixes in 4 commits and one with 50 in 100 share a ratio but are
    # not the same file.
    out["past_bug_fix_count"] = float(sum(
        1 for c in past_commits
        if any(k in c.message.lower() for k in bug_keywords)))

    # Mean gap between commits, in days. Distinguishes a steady trickle from a
    # file that was rewritten twice and then left alone.
    if len(past_commits) > 1:
        span = (newest.committed_at - oldest.committed_at).total_seconds()
        out["mean_commit_interval"] = float(span / 86400.0 / (len(past_commits) - 1))

    return out


# Round 6. The ablation still says history carries the signal, and the eight
# features above describe each file in isolation over long spans. These add
# short-term momentum and the activity of the file's surroundings: its folder
# and the files it is coupled to. All of them use pre-snapshot commits only.
CONTEXT_FEATURES = [
    "commits_30d",               # momentum at three horizons; the matched
    "commits_90d",               # window count stays the persistence baseline
    "commits_180d",              # and is still never a model input
    "recent_bug_fix_count",      # bug fixes inside the matched window
    "minor_contributors",        # authors with < 5% of commits (Bird et al. 2011)
    "activity_trend",            # log((late half + 1) / (early half + 1))
    "recent_co_change_degree",   # distinct partners in the matched window
    "coupled_activity",          # partners' recent activity, weighted by coupling
    "dir_recent_commits",        # recent commits to other files in the folder
]

# Commits touching more files than this are bulk edits (renames, formatting,
# licence headers) rather than logical coupling; the co-change mining
# literature drops them for the same reason (Zimmermann et al., ICSE 2004).
MAX_COUPLING_COMMIT = 30


class SnapshotContext:
    """Repository-wide tallies at one snapshot, built once per mining run."""

    def __init__(self, by_path: dict, sha_to_paths: dict, *,
                 snapshot_date: datetime, window_start: datetime):
        self.sha_to_paths = sha_to_paths
        self.recent_count: dict = {}
        self.dir_sha_count: dict = {}
        for path, records in by_path.items():
            n = 0
            d = path.rsplit("/", 1)[0] if "/" in path else ""
            for r in records:
                if window_start <= r.committed_at <= snapshot_date:
                    n += 1
                    bucket = self.dir_sha_count.setdefault(d, {})
                    bucket[r.sha] = bucket.get(r.sha, 0) + 1
            if n:
                self.recent_count[path] = n


def compute_context(past_commits, *, snapshot_date: datetime, window_start: datetime,
                    bug_keywords, ctx: SnapshotContext, file_rel_path: str) -> dict:
    """The CONTEXT_FEATURES for one file. past_commits newest first, as in compute."""
    out = {name: 0.0 for name in CONTEXT_FEATURES}
    if not past_commits:
        return out

    def since(days):
        return sum(1 for c in past_commits
                   if (snapshot_date - c.committed_at).total_seconds() <= days * 86400)

    out["commits_30d"] = float(since(30))
    out["commits_90d"] = float(since(90))
    out["commits_180d"] = float(since(180))

    recent = [c for c in past_commits if c.committed_at >= window_start]
    out["recent_bug_fix_count"] = float(sum(
        1 for c in recent if any(k in c.message.lower() for k in bug_keywords)))

    authors = Counter(c.author_email for c in past_commits)
    out["minor_contributors"] = float(sum(
        1 for n in authors.values() if n / len(past_commits) < 0.05))

    middle = window_start + (snapshot_date - window_start) / 2
    late = sum(1 for c in recent if c.committed_at >= middle)
    out["activity_trend"] = float(math.log((late + 1.0) / (len(recent) - late + 1.0)))

    partners: set = set()
    weighted = 0.0
    for c in past_commits:
        touched = ctx.sha_to_paths.get(c.sha, ())
        if len(touched) > MAX_COUPLING_COMMIT:
            continue
        for p in touched:
            if p == file_rel_path:
                continue
            weighted += ctx.recent_count.get(p, 0)
            if c.committed_at >= window_start:
                partners.add(p)
    out["recent_co_change_degree"] = float(len(partners))
    out["coupled_activity"] = float(weighted / len(past_commits))

    d = file_rel_path.rsplit("/", 1)[0] if "/" in file_rel_path else ""
    bucket = ctx.dir_sha_count.get(d, {})
    alone = sum(1 for c in recent if bucket.get(c.sha, 0) == 1)
    out["dir_recent_commits"] = float(max(0, len(bucket) - alone))
    return out


def count_loc(text: str | None) -> float:
    """Non-blank lines. Not a model feature -- a size control and a baseline.

    There is currently no size column anywhere in the corpus, which blocks both
    the rank-by-size baseline the field now expects and any test of whether the
    metrics are really measuring size.
    """
    if not text:
        return 0.0
    return float(sum(1 for line in text.splitlines() if line.strip()))
