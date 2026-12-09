"""Corpus-level statistics: the right test, the right unit, the right effect size.

What was wrong
--------------
Three separate problems with the reported statistics.

1. The unit of analysis. Twenty repetitions of 5-fold CV on one repository were
   fed to a Wilcoxon test as twenty independent observations. They share
   training data, so they are pseudo-replicates: the variance estimate is too
   small and the p-value is anti-conservative. With enough repetitions any
   difference becomes "significant" (Dietterich, Neural Computation
   10(7):1895-1923, 1998). Demsar (JMLR 7:1-30, 2006) is explicit that the
   Wilcoxon test compares algorithms *across datasets*, one observation each.
   The correct N here is 18 repositories, not 360 trials.

2. No corpus-level test and no correction. Eighteen independent tests at
   alpha = 0.05 give a 60% chance of at least one false positive under a global
   null, and nothing aggregated the repositories into a single claim.

3. The effect size. Cohen's d was computed on paired differences with
   numpy's default ddof=0, which is d_z rather than d, and is parametric on
   non-normal zero-inflated data. Arcuri and Briand (ICSE 2011; STVR
   24(3):219-250, 2014) prescribe a non-parametric standardised effect size
   alongside non-parametric tests, which for paired data is Cliff's delta.

What this does
--------------
Friedman omnibus with the Iman-Davenport correction over the 18 x k matrix of
per-repository scores, then Bonferroni-Dunn against the GA as the control --
more powerful than Nemenyi for a one-against-all design because it makes k-1
comparisons rather than k(k-1)/2. Per-repository results stay as a secondary
table with Benjamini-Hochberg q-values and Cliff's delta, which is what an
exploratory per-subject table should carry.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import stats


def cliffs_delta(a, b) -> tuple[float, str]:
    """Non-parametric effect size: P(a > b) - P(a < b), in [-1, 1].

    Thresholds are Romano et al.'s, the ones the SE literature uses:
    negligible < 0.147, small < 0.33, medium < 0.474, large above.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = np.sign(a[:, None] - b[None, :])
    d = float(diff.sum() / (len(a) * len(b)))
    m = abs(d)
    label = ("negligible" if m < 0.147 else "small" if m < 0.33
             else "medium" if m < 0.474 else "large")
    return d, label


def benjamini_hochberg(pvals) -> list[float]:
    """BH-adjusted q-values, preserving input order."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # Enforce monotonicity from the largest p downwards.
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out.tolist()


def friedman_with_posthoc(matrix, names, control_index=0, alpha=0.05) -> dict:
    """Friedman (Iman-Davenport corrected) plus Bonferroni-Dunn against a control.

    matrix: datasets x methods, where a *lower* value is better (MSE), so it is
    ranked ascending. Pass -R2 if the metric is better-is-higher.
    """
    M = np.asarray(matrix, float)
    N, k = M.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, M)
    avg = ranks.mean(axis=0)

    chi2 = 12.0 * N / (k * (k + 1)) * (np.sum(avg ** 2) - k * (k + 1) ** 2 / 4.0)
    # Iman-Davenport: less conservative than the raw chi-square statistic.
    denom = N * (k - 1) - chi2
    if denom <= 0:
        F, p_f = float("inf"), 0.0
    else:
        F = (N - 1) * chi2 / denom
        p_f = float(1 - stats.f.cdf(F, k - 1, (k - 1) * (N - 1)))

    se = np.sqrt(k * (k + 1) / (6.0 * N))
    # Bonferroni-Dunn: k-1 comparisons against one control.
    z_crit = stats.norm.ppf(1 - alpha / (2 * (k - 1)))
    cd = z_crit * se

    comparisons = []
    for i, name in enumerate(names):
        if i == control_index:
            continue
        z = (avg[i] - avg[control_index]) / se
        p_raw = 2 * (1 - stats.norm.cdf(abs(z)))
        comparisons.append({
            "method": name, "avg_rank": float(avg[i]),
            "rank_diff": float(avg[i] - avg[control_index]),
            "z": float(z), "p_unadjusted": float(p_raw),
            "p_bonferroni_dunn": float(min(1.0, p_raw * (k - 1))),
            "differs_from_control": bool(abs(avg[i] - avg[control_index]) > cd),
        })

    return {
        "n_datasets": int(N), "n_methods": int(k),
        "average_ranks": {n: float(r) for n, r in zip(names, avg)},
        "control": names[control_index],
        "friedman_chi2": float(chi2),
        "iman_davenport_F": float(F), "p_value": p_f,
        "significant": bool(p_f < alpha),
        "critical_difference": float(cd),
        "comparisons": comparisons,
    }


def _load(results_dir: str) -> tuple[list, dict, dict]:
    """Collect per-repository mean scores for every arm, plus the paired trials."""
    arms = {}
    trials = {}
    repos = []
    for d in sorted(glob.glob(os.path.join(results_dir, "*_clean"))):
        repo = os.path.basename(d)[:-6]
        if repo.endswith("_bugfix"):
            continue
        bp, sp = (os.path.join(d, f) for f in
                  ("baseline_results.json", "stats_results.json"))
        if not (os.path.exists(bp) and os.path.exists(sp)):
            continue
        b, s = json.load(open(bp)), json.load(open(sp))
        repos.append(repo)
        for key, label in [("ga_selected", "GA subset"),
                           ("all_features", "All features"),
                           ("random_subset", "Random subset"),
                           ("xgb_ga_tuned", "XGBoost"),
                           ("persistence", "Persistence"),
                           ("mean_predictor", "Mean predictor")]:
            v = b.get(key, {})
            arms.setdefault(label, {})[repo] = v.get("mean") if isinstance(v, dict) else None
        trials[repo] = {"ga": s.get("ga_mses", []), "all": s.get("all_mses", [])}
    return repos, arms, trials


def run(results_dir: str = "data/results",
        output_path: str = "results/corpus_statistics.json") -> dict:
    repos, arms, trials = _load(results_dir)
    labels = [k for k in arms if all(arms[k].get(r) is not None for r in repos)]
    labels.sort(key=lambda l: 0 if l == "GA subset" else 1)
    matrix = [[arms[l][r] for l in labels] for r in repos]

    omnibus = friedman_with_posthoc(matrix, labels, control_index=0)

    per_repo = []
    raw_p = []
    for r in repos:
        ga, al = trials[r]["ga"], trials[r]["all"]
        if not ga or not al:
            continue
        try:
            stat, p = stats.wilcoxon(np.array(al) - np.array(ga),
                                     alternative="two-sided", zero_method="pratt")
        except ValueError:
            stat, p = 0.0, 1.0
        d, lab = cliffs_delta(al, ga)
        per_repo.append({"repo": r, "wilcoxon_statistic": float(stat),
                         "p_unadjusted": float(p), "cliffs_delta": d,
                         "effect": lab,
                         "improvement_pct": (np.mean(al) - np.mean(ga)) /
                                            (np.mean(al) + 1e-12) * 100})
        raw_p.append(float(p))

    for row, q in zip(per_repo, benjamini_hochberg(raw_p)):
        row["q_bh"] = q
        row["significant_bh"] = bool(q < 0.05)

    payload = {
        "note": ("Corpus-level inference treats the repository as the unit of "
                 "analysis (N = %d), not the cross-validation trial. Per-repository "
                 "tests are secondary and carry Benjamini-Hochberg q-values."
                 % len(repos)),
        "repositories": repos,
        "methods": labels,
        "omnibus": omnibus,
        "per_repository": per_repo,
        "n_significant_unadjusted": sum(1 for r in per_repo if r["p_unadjusted"] < 0.05),
        "n_significant_bh": sum(1 for r in per_repo if r["significant_bh"]),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    json.dump(payload, open(output_path, "w"), indent=2)

    print("=" * 78)
    print("FRIEDMAN OMNIBUS over %d repositories x %d methods" % (len(repos), len(labels)))
    print("=" * 78)
    for n, r in sorted(omnibus["average_ranks"].items(), key=lambda kv: kv[1]):
        print("  %-16s average rank %.2f" % (n, r))
    print("\n  Iman-Davenport F = %.3f, p = %.6f  -> %s"
          % (omnibus["iman_davenport_F"], omnibus["p_value"],
             "methods differ" if omnibus["significant"] else "no difference detected"))
    print("  critical difference (Bonferroni-Dunn, alpha=0.05) = %.3f"
          % omnibus["critical_difference"])
    print("\n  against the control (%s):" % omnibus["control"])
    for c in sorted(omnibus["comparisons"], key=lambda c: c["avg_rank"]):
        print("    %-16s rank diff %+.2f  p=%.5f (adj %.5f)  %s"
              % (c["method"], c["rank_diff"], c["p_unadjusted"],
                 c["p_bonferroni_dunn"],
                 "DIFFERS" if c["differs_from_control"] else "not distinguishable"))

    print("\n" + "=" * 78)
    print("PER REPOSITORY (secondary): Cliff's delta and BH-adjusted q")
    print("=" * 78)
    print("  %-12s%10s%10s%10s%12s  %s"
          % ("repo", "impr%", "p", "q (BH)", "Cliff's d", "effect"))
    for r in sorted(per_repo, key=lambda r: -r["improvement_pct"]):
        print("  %-12s%+10.2f%10.5f%10.5f%+12.3f  %s%s"
              % (r["repo"], r["improvement_pct"], r["p_unadjusted"], r["q_bh"],
                 r["cliffs_delta"], r["effect"],
                 "  *" if r["significant_bh"] else ""))
    print("\n  significant before correction: %d/%d   after Benjamini-Hochberg: %d/%d"
          % (payload["n_significant_unadjusted"], len(per_repo),
             payload["n_significant_bh"], len(per_repo)))
    print("  -> %s" % output_path)
    return payload


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--output", default="results/corpus_statistics.json")
    a = p.parse_args()
    run(a.results_dir, a.output)
