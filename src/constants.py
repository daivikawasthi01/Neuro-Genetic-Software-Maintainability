"""
constants.py — Shared feature category definitions.

Category C now includes code_churn and added_deleted_ratio, computed via
git log --numstat (single subprocess call per file, ~10-50ms). This replaces
the old commit.stats.total approach which ran git diff once per commit and
was prohibitively slow. The new approach is safe for FastAPI backends.
"""

# Category A: Structural — code complexity and OOP design
CATEGORY_A_STRUCTURAL = [
    'avg_cyclomatic_complexity',
    'halstead_volume',
    'halstead_effort',
    'depth_of_inheritance_tree',
    'number_of_methods_per_class',
    'weighted_methods_per_class',
    'nesting_depth',
    'class_coupling',
]

# Category B: Textual — readability and documentation quality
CATEGORY_B_TEXTUAL = [
    'comment_density',
    'whitespace_ratio',
    'docstring_presence',
    'avg_identifier_length',
    'code_duplication_pct',
]

# Category C: Evolutionary — Git history signals
CATEGORY_C_EVOLUTIONARY = [
    'commit_frequency',
    'author_count',
    'bug_fix_ratio',
    'code_age_days',
    'code_churn',           # total lines added + deleted (git log --numstat)
    'added_deleted_ratio',  # lines added / lines deleted (git log --numstat)
    # Added after the ablation showed this dimension carrying almost all the
    # signal while holding the fewest features. Definitions in
    # src/process_metrics.py; measured gain +0.038 mean R2 over 18 repos,
    # paired Wilcoxon p = 0.0001.
    'days_since_last_change',   # code_age_days measures the OLDEST commit
    'recent_churn',             # code_churn is all-time, so confounded with age
    'recent_author_count',      # author_count is all-time
    'ownership_ratio',          # top contributor's share (Bird et al.)
    'change_entropy',           # scattering of change over time (Hassan 2009)
    'co_change_degree',         # distinct files touched in the same commits
    'past_bug_fix_count',       # the count behind bug_fix_ratio, previously discarded
    'mean_commit_interval',     # burstiness of change
    # Round 6: momentum and surroundings (src/process_metrics.CONTEXT_FEATURES)
    'commits_30d', 'commits_90d', 'commits_180d', 'recent_bug_fix_count',
    'minor_contributors', 'activity_trend', 'recent_co_change_degree',
    'coupled_activity', 'dir_recent_commits',
]

ALL_FEATURES = CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL + CATEGORY_C_EVOLUTIONARY

CATEGORY_LABELS = {
    'A': 'Structural',
    'B': 'Textual',
    'C': 'Evolutionary',
}