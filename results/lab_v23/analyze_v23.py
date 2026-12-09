"""Round 13: GA per-generation history on the 18 + reproducibility check against round 11.

    python -I results/lab_v23/analyze_v23.py      (from the repo root)
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R11 = os.path.join(HERE, "..", "lab_v21")
same_feat = same_r2 = 0
rows, curves = [], {}
for p in sorted(glob.glob(os.path.join(HERE, "*12mOF_gah_s42_lab.json"))):
    n = os.path.basename(p).replace("12mOF_gah_s42_lab.json", "")
    j = json.load(open(p))
    o = json.load(open(os.path.join(R11, n + "12mOF_s42_lab.json")))
    f0 = j["folds"][0]
    h, srch = f0["ga_robust_history"], f0["ga_robust_search"]
    feats13, feats11 = f0["ga_robust_features"], o["folds"][0]["ga_robust_features"]
    r13 = np.mean([f["r2"]["ga_robust"] for f in j["folds"]])
    r11 = np.mean([f["r2"]["ga_robust"] for f in o["folds"]])
    same_feat += feats13 == feats11
    same_r2 += abs(r13 - r11) < 1e-6
    ref = srch["reference_mse"]
    cv_r2 = [1 - g["best_mse"] / ref for g in h]
    curves[n] = {"fitness": [g["best_fitness"] for g in h], "cv_r2": cv_r2,
                 "n_features": [g["n_features"] for g in h]}
    first_best = next(i for i, g in enumerate(h) if g["best_fitness"] >= max(x["best_fitness"] for x in h) - 1e-12) + 1
    rows.append((n, len(h), h[0]["best_fitness"], h[-1]["best_fitness"], first_best, cv_r2[0], cv_r2[-1],
                 h[0]["n_features"], h[-1]["n_features"], srch["n_selected"], feats13 == feats11, r13 - r11))
print("%-14s %4s %8s %8s %6s %7s %7s %5s %5s %5s %6s %8s" % (
    "repo", "gens", "fit g1", "fit end", "best@", "cvR2 g1", "cvR2 end", "k g1", "k end", "final", "same?", "dR2"))
for r in rows:
    print("%-14s %4d %8.3f %8.3f %6d %7.3f %7.3f %5d %5d %5d %6s %+8.4f" % r)
print("\nrepos: %d | same features as round 11: %d | same R2 as round 11: %d" % (len(rows), same_feat, same_r2))
print("generations run: %s (stagnation stop if < 8)" % sorted({r[1] for r in rows}))
print("best fitness first reached at generation: mean %.1f, median %d" % (
    np.mean([r[4] for r in rows]), np.median([r[4] for r in rows])))
print("fitness gain gen1 -> last: mean %+.3f; CV R2 gen1 -> last: %.3f -> %.3f" % (
    np.mean([r[3] - r[2] for r in rows]), np.mean([r[5] for r in rows]), np.mean([r[6] for r in rows])))
json.dump(curves, open(os.path.join(HERE, "ga_curves.json"), "w"), indent=1)
