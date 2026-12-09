"""Round 11 (NOT nested, --selection full) vs round 10 (nested), 19 features, 27 repos.

    python -I analyze_v21.py <round10 results dir> out_v21_a ... out_v21_e
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ORIG = {"caffeine", "commons-io", "pandas", "pydantic", "rxjs", "scrapy", "sqlalchemy", "vitest", "zod"}
ARMS = ["ga_robust", "all", "random_subset", "xgb_ga", "nncp"]
LAB = {"ga_robust": "GA-ANN", "all": "All", "random_subset": "Random", "xgb_ga": "XGB-GA", "nncp": "NNCP"}


def load(dirs, suffix):
    R = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*" + suffix), recursive=True):
            n = os.path.basename(p).replace("12m" + suffix, "")
            j = json.load(open(p))
            R[n] = {a: [f["r2"][a] for f in j["folds"] if a in f["r2"]] for a in ARMS}
            R[n]["_k"] = j["mean_n_selected"].get("ga_robust")
            R[n]["_nf"] = j["n_features"]
            R[n]["_complete"] = j.get("complete")
            R[n]["_sel"] = j["config"].get("selection", "nested")
    return R


def m(v):
    return float(np.mean(v)) if v else float("nan")


def tost(d, delta):
    d = np.asarray(d)
    return max(wilcoxon(d + delta, alternative="greater", zero_method="pratt").pvalue,
               wilcoxon(d - delta, alternative="less", zero_method="pratt").pvalue)


r10 = load([sys.argv[1]], "O_s42_lab.json")
r11 = load(sys.argv[2:], "OF_s42_lab.json")
print("round 10: %d datasets | round 11: %d datasets (selection=%s, incomplete: %s)\n" % (
    len(r10), len(r11), {r11[n]["_sel"] for n in r11}, [n for n in r11 if not r11[n]["_complete"]]))

print("%-14s %4s" % ("repo", "set") + "".join("%8s" % LAB[a] for a in ARMS)
      + "   k/n    beats   | R10 GA   R10 All")
wins4, wins3 = [], []
for n in sorted(r11, key=lambda n: (n not in ORIG, n)):
    s = {a: m(r11[n][a]) for a in ARMS}
    beats = [LAB[a] for a in ARMS[1:] if s["ga_robust"] > s[a]]
    if len(beats) == 4:
        wins4.append(n)
    if {"All", "Random", "NNCP"} <= set(beats):
        wins3.append(n)
    print("%-14s %4s" % (n, "orig" if n in ORIG else "new") + "".join("%+8.3f" % s[a] for a in ARMS)
          + "  %4.1f/%-2d  %-5s  | %+.3f  %+.3f" % (
              r11[n]["_k"], r11[n]["_nf"], "ALL4" if len(beats) == 4 else "%d/4" % len(beats),
              m(r10[n]["ga_robust"]) if n in r10 else float("nan"),
              m(r10[n]["all"]) if n in r10 else float("nan")))

ok = [n for n in r11 if n != "zod"]
print("\nMEAN excl. zod   " + "".join("%+8.3f" % np.mean([m(r11[n][a]) for n in ok]) for a in ARMS))
print("R10 same repos   " + "".join("%+8.3f" % np.mean([m(r10[n][a]) for n in ok if n in r10]) for a in ARMS))
print("GA-ANN beats all 4: %d/%d %s" % (len(wins4), len(r11), sorted(wins4)))
print("GA-ANN beats All+Random+NNCP: %d/%d %s\n" % (len(wins3), len(r11), sorted(wins3)))

print("## GA-ANN vs each comparison, round 11 (repo level n=27, fold level)")
for b in ARMS[1:]:
    names = [n for n in r11 if r11[n][b] and r11[n]["ga_robust"]]
    d = [m(r11[n]["ga_robust"]) - m(r11[n][b]) for n in names]
    fd = sum(([x - y for x, y in zip(r11[n]["ga_robust"], r11[n][b])] for n in names), [])
    line = "  vs %-7s median diff %+.3f  repos %2d/%d p=%.4f (W=%.0f) | folds %3d/%d p=%.4f" % (
        LAB[b], np.median(d), sum(x > 0 for x in d), len(d), wilcoxon(d, zero_method="pratt").pvalue,
        wilcoxon(d, zero_method="pratt").statistic, sum(x > 0 for x in fd), len(fd),
        wilcoxon(fd, zero_method="pratt").pvalue)
    if b == "all":
        line += " | TOST folds +-0.05 p=%.4f +-0.10 p=%.4f" % (tost(fd, 0.05), tost(fd, 0.10))
    print(line)

print("\n## What dropping nesting changed (round 11 minus round 10, same repos)")
both = [n for n in r11 if n in r10 and n != "zod"]
for a in ARMS:
    d = [m(r11[n][a]) - m(r10[n][a]) for n in both]
    print("  %-7s %+.3f  up on %2d/%d  p=%.4f" % (LAB[a], np.mean(d), sum(x > 0 for x in d), len(d),
                                                wilcoxon(d, zero_method="pratt").pvalue))
gap10 = [m(r10[n]["ga_robust"]) - m(r10[n]["all"]) for n in both]
gap11 = [m(r11[n]["ga_robust"]) - m(r11[n]["all"]) for n in both]
print("  GA-ANN minus All: nested %+.3f -> not nested %+.3f" % (np.mean(gap10), np.mean(gap11)))
