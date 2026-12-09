"""Round 12: RQ2 ablation and RQ4 sensitivity, against round 11 (same protocol, folds, seed).

    python -I analyze_v22.py <round11 results dir> out_v22_a ... out_v22_e           # the 18 (default)
    python -I analyze_v22.py --all <round11 results dir> out_v22_a ... out_v22_e     # all 27

The 18 = round 11's repos where GA-ANN beat All, Random and NNCP (12) or came within
0.02 of All (6). Chosen from round 11's outcome, so no p-value on them is a clean test.

RQ2  all / cat_A / cat_B / cat_C / cat_AB / cat_AC / cat_BC, all with the `all` arm's
     hyperparameters. Check: this run's `all` should reproduce round 11's `all`.
RQ4  GA size weight beta 0.1 / 0.5 / 1.0 (0.5 = round 11 ga_robust) and population
     10 / 20 (10 = round 11).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

ABL = ["all", "cat_A", "cat_B", "cat_C", "cat_AB", "cat_AC", "cat_BC"]
NAME = {"all": "A+B+C", "cat_A": "A", "cat_B": "B", "cat_C": "C",
        "cat_AB": "A+B", "cat_AC": "A+C", "cat_BC": "B+C"}


def load(dirs, suffix):
    R = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*12m" + suffix + "_s42_lab.json"), recursive=True):
            n = os.path.basename(p).replace("12m" + suffix + "_s42_lab.json", "")
            R[n] = json.load(open(p))
    return R


def fm(j, arm):
    v = [f["r2"][arm] for f in j["folds"] if arm in f["r2"]]
    return float(np.mean(v)) if v else float("nan")


def p_w(d):
    d = [x for x in d if np.isfinite(x)]
    return wilcoxon(d, zero_method="pratt").pvalue if len(d) > 5 and any(d) else float("nan")


REPOS18 = {"apollo-client", "commons-lang", "mockito", "poetry", "vite", "caffeine", "hono", "npgsql",
           "pydantic", "query", "rxjs", "textual",                          # beat All, Random, NNCP
           "commons-io", "pandas", "scrapy", "nlog", "dask", "typeorm"}     # within 0.02 of All
argv = sys.argv[1:]
ALL27 = "--all" in argv
argv = [a for a in argv if a != "--all"]
r11 = load([argv[0]], "OF")
dirs = argv[1:]
abl, b010, b100, p20 = (load(dirs, s) for s in ("OF_abl", "OF_b010", "OF_b100", "OF_p20"))
print("round 11: %d | round 12: abl %d, beta0.1 %d, beta1.0 %d, pop20 %d" % (
    len(r11), len(abl), len(b010), len(b100), len(p20)))
inc = sorted(n for D in (abl, b010, b100, p20) for n in D if not D[n].get("complete"))
print("incomplete:", inc or "none")
keep = (lambda n: True) if ALL27 else (lambda n: n in REPOS18)
print("REPO SET: %s\n" % ("all 27" if ALL27 else "the 18 (12 wins + 6 close in round 11)"))

# ---------------------------------------------------------------- RQ2
print("=" * 78 + "\nRQ2 ablation: fold-mean R2 (each arm uses the `all` arm's hyperparameters)")
print("%-14s" % "repo" + "".join("%8s" % NAME[a] for a in ABL) + "   best    | R11 all  diff")
names = sorted(n for n in abl if keep(n))
rows, rep = {}, []
for n in names:
    s = {a: fm(abl[n], a) for a in ABL}
    rows[n] = s
    best = max(ABL, key=lambda a: s[a])
    r11all = fm(r11[n], "all") if n in r11 else float("nan")
    rep.append(abs(s["all"] - r11all))
    print("%-14s" % n + "".join("%+8.3f" % s[a] for a in ABL) + "   %-6s | %+.3f  %+.4f" % (
        NAME[best], r11all, s["all"] - r11all))
print("\nMEAN          " + "".join("%+8.3f" % np.mean([rows[n][a] for n in names]) for a in ABL))
print("MEDIAN        " + "".join("%+8.3f" % np.median([rows[n][a] for n in names]) for a in ABL))
print("best on       " + "".join("%8d" % sum(max(ABL, key=lambda a: rows[n][a]) == b for n in names)
                                 for b in ABL))
print("reproduces round 11 `all`: max |diff| %.4f, mean |diff| %.4f over %d repos" % (
    max(rep), np.mean(rep), len(rep)))

print("\nSingle categories (repo-level Wilcoxon, n=%d):" % len(names))
for a, b in (("cat_C", "cat_A"), ("cat_C", "cat_B"), ("cat_A", "cat_B")):
    d = [rows[n][a] - rows[n][b] for n in names]
    print("  %-3s vs %-3s  mean %+.3f  %2d/%d  p=%.4f" % (NAME[a], NAME[b], np.mean(d),
                                                        sum(x > 0 for x in d), len(d), p_w(d)))
print("What each category adds on top of the other two (all minus the pair without it):")
for cat, pair in (("A", "cat_BC"), ("B", "cat_AC"), ("C", "cat_AB")):
    d = [rows[n]["all"] - rows[n][pair] for n in names]
    print("  +%s  mean %+.3f  helps %2d/%d  p=%.4f" % (cat, np.mean(d), sum(x > 0 for x in d), len(d), p_w(d)))

# ---------------------------------------------------------------- RQ4
print("\n" + "=" * 78 + "\nRQ4 sensitivity: GA-ANN fold-mean R2 and features kept (k)")
print("%-14s %15s %15s %15s | %15s" % ("repo", "beta 0.1", "beta 0.5 (R11)", "beta 1.0", "pop 20"))
cols = {"b0.1": [], "b0.5": [], "b1.0": [], "p10": [], "p20": []}
ks = {k: [] for k in cols}
sens = sorted(n for n in set(b010) & set(b100) & set(p20) & set(r11) if keep(n))
for n in sens:
    v = {"b0.1": (b010[n], "ga_acc"), "b0.5": (r11[n], "ga_robust"), "b1.0": (b100[n], "ga_acc"),
         "p20": (p20[n], "ga_robust")}
    out = {}
    for k, (j, arm) in v.items():
        out[k] = (fm(j, arm), j["mean_n_selected"].get(arm, float("nan")))
    print("%-14s" % n + "".join(" %+7.3f (%4.1f)" % out[k] for k in ("b0.1", "b0.5", "b1.0"))
          + " | %+7.3f (%4.1f)" % out["p20"])
    for k in ("b0.1", "b0.5", "b1.0", "p20"):
        cols[k].append(out[k][0])
        ks[k].append(out[k][1])
nf = np.mean([r11[n]["n_features"] for n in sens])


def summary(mask, label):
    idx = [i for i, n in enumerate(sens) if mask(n)]
    print("%-14s" % label + "".join(" %+7.3f (%4.1f)" % (np.mean([cols[k][i] for i in idx]),
                                                         np.mean([ks[k][i] for i in idx]))
                                    for k in ("b0.1", "b0.5", "b1.0"))
          + " | %+7.3f (%4.1f)" % (np.mean([cols["p20"][i] for i in idx]), np.mean([ks["p20"][i] for i in idx])))


print()
summary(lambda n: True, "MEAN all")
summary(lambda n: n != "zod", "MEAN excl zod")
print("(features available after the 0.95 filter: %.1f on average)" % nf)
if len(sens) > 5:
    print("Friedman across beta 0.1/0.5/1.0: p=%.4f" % friedmanchisquare(
        cols["b0.1"], cols["b0.5"], cols["b1.0"]).pvalue)
for k, lab in (("b0.1", "beta 0.1"), ("b1.0", "beta 1.0"), ("p20", "pop 20")):
    d = [a - b for a, b in zip(cols[k], cols["b0.5"])]
    print("  %-8s vs round 11: mean %+.3f  better on %2d/%d  p=%.4f   k %+.1f" % (
        lab, np.mean(d), sum(x > 0 for x in d), len(d), p_w(d), np.mean(ks[k]) - np.mean(ks["b0.5"])))
