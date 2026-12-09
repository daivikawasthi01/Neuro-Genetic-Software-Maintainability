"""Round 10 findings (original 19 features): python -I analyze_v20.py out_v20_a ... out_v20_e

The first paper's comparison set, leak-free, 27 one-year datasets.
"""
import glob
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

ORIG = {"caffeine", "commons-io", "pandas", "pydantic", "rxjs", "scrapy", "sqlalchemy", "vitest", "zod"}
ARMS = ["ga_robust", "all", "random_subset", "xgb_ga", "nncp"]
LAB = {"ga_robust": "GA-ANN", "all": "AllFeat", "random_subset": "Random", "xgb_ga": "XGB-GA", "nncp": "NNCP"}
R = {}
for d in sys.argv[1:]:
    for p in glob.glob(d + "/**/*12mO_s42_lab.json", recursive=True):
        n = p.replace("\\", "/").split("/")[-1].replace("12mO_s42_lab.json", "")
        j = json.load(open(p))
        R[n] = {a: [f["r2"][a] for f in j["folds"] if a in f["r2"]] for a in ARMS}
        R[n]["_complete"] = j.get("complete")
        R[n]["_nsel"] = j["mean_n_selected"].get("ga_robust")
        R[n]["_nnncp"] = j["mean_n_selected"].get("nncp")
        R[n]["_nf"] = j["n_features"]
m = lambda v: float(np.mean(v)) if v else float("nan")
print("%-14s %4s" % ("repo", "set") + "".join("%9s" % LAB[a] for a in ARMS) + "   feats(GA/NNCP/all)  best      GA-ANN beats all 4?")
wins = []
for n in sorted(R, key=lambda n: (n not in ORIG, n)):
    r = R[n]
    s = {a: m(r[a]) for a in ARMS}
    best = max(s, key=s.get)
    w = s["ga_robust"] > max(v for a, v in s.items() if a != "ga_robust")
    wins.append((n, w))
    print("%-14s %4s" % (n, "orig" if n in ORIG else "new") + "".join("%+9.3f" % s[a] for a in ARMS)
          + "   %4.1f / %4.1f / %d    %-9s %s%s" % (r["_nsel"], r["_nnncp"], r["_nf"], LAB[best],
                                                  "WIN" if w else "-", "" if r["_complete"] else " (incomplete)"))
print("%-19s" % "MEAN" + "".join("%+9.3f" % np.mean([m(R[n][a]) for n in R]) for a in ARMS))
print("GA-ANN beats all four comparisons on %d/%d datasets (orig %d/%d, new %d/%d)\n" % (
    sum(w for _, w in wins), len(wins), sum(w for n, w in wins if n in ORIG), sum(n in ORIG for n, _ in wins),
    sum(w for n, w in wins if n not in ORIG), sum(n not in ORIG for n, _ in wins)))
print("## GA-ANN against each comparison (paired across datasets and folds)")
for b in ARMS[1:]:
    names = [n for n in R if R[n][b] and R[n]["ga_robust"]]
    d = [m(R[n]["ga_robust"]) - m(R[n][b]) for n in names]
    fd = sum(([x - y for x, y in zip(R[n]["ga_robust"], R[n][b])] for n in names), [])
    print("  vs %-8s %+.3f  datasets %2d/%d p=%.3f | folds %3d/%d p=%.4f" % (
        LAB[b], np.mean(d), sum(x > 0 for x in d), len(d), wilcoxon(d, zero_method="pratt").pvalue,
        sum(x > 0 for x in fd), len(fd), wilcoxon(fd, zero_method="pratt").pvalue))

# side by side with round 9 (same repos and folds, ~45-feature pool)
P = {}
for p in glob.glob("C:/Users/Dell/OneDrive/Desktop/btp/results/lab_v19/*12mP_fc_s42_lab.json"):
    n = p.replace("\\", "/").split("/")[-1].replace("12mP_fc_s42_lab.json", "")
    j = json.load(open(p))
    P[n] = {a: float(np.mean([f["r2"][a] for f in j["folds"] if a in f["r2"]])) for a in ARMS}
both = [n for n in R if n in P]
print("\n## 19 original features vs the ~45-feature pool (mean R2 over %d repos)" % len(both))
for a in ARMS:
    print("  %-8s 19 feats %+.3f | 45 feats %+.3f" % (LAB[a], np.mean([m(R[n][a]) for n in both]),
                                                   np.mean([P[n][a] for n in both])))
