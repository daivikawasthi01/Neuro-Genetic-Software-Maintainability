"""The thesis' own result files, read as they are committed in results/.

Round 11 (results/lab_v21/*12mOF_s42_lab.json): the first paper's comparison
arms, selection on all rows (non-nested), 19 original features, honest early
stopping. Round 12 (results/lab_v22/): the category ablation (RQ2) and the GA
sensitivity runs (RQ4: size weight beta 0.1 / 1.0, population 20).

The repository set is fixed to the 18 repositories reported in the thesis.
No p-values are shown for this set.
"""
from __future__ import annotations

import json
from functools import lru_cache
from statistics import mean, median

from app import config
from services.features import CATEGORY, LABEL, ORIG19

REPOS = ("apollo-client", "commons-lang", "mockito", "poetry", "vite", "caffeine", "hono",
         "npgsql", "pydantic", "query", "rxjs", "textual", "commons-io", "pandas", "scrapy",
         "nlog", "dask", "typeorm")

REPO_META = {
    "apollo-client": ("TypeScript", "https://github.com/apollographql/apollo-client"),
    "commons-lang": ("Java", "https://github.com/apache/commons-lang"),
    "mockito": ("Java", "https://github.com/mockito/mockito"),
    "poetry": ("Python", "https://github.com/python-poetry/poetry"),
    "vite": ("TypeScript", "https://github.com/vitejs/vite"),
    "caffeine": ("Java", "https://github.com/ben-manes/caffeine"),
    "hono": ("TypeScript", "https://github.com/honojs/hono"),
    "npgsql": ("C#", "https://github.com/npgsql/npgsql"),
    "pydantic": ("Python", "https://github.com/pydantic/pydantic"),
    "query": ("TypeScript", "https://github.com/TanStack/query"),
    "rxjs": ("TypeScript", "https://github.com/ReactiveX/rxjs"),
    "textual": ("Python", "https://github.com/Textualize/textual"),
    "commons-io": ("Java", "https://github.com/apache/commons-io"),
    "pandas": ("Python", "https://github.com/pandas-dev/pandas"),
    "scrapy": ("Python", "https://github.com/scrapy/scrapy"),
    "nlog": ("C#", "https://github.com/NLog/NLog"),
    "dask": ("Python", "https://github.com/dask/dask"),
    "typeorm": ("TypeScript", "https://github.com/typeorm/typeorm"),
}

ARMS = [
    ("ga_robust", "GA-ANN", "Screening to 14 features, then the robust GA; ANN ensemble on the "
                            "GA's subset (the thesis method)."),
    ("all", "All-Features ANN", "The same ANN ensemble on every feature left after the "
                                "correlation filter."),
    ("random_subset", "Random-Subset ANN", "The ANN on a random subset of the same size as the "
                                           "GA's: does the GA beat chance?"),
    ("xgb_ga", "XGB-GA", "Tuned XGBoost on the GA's subset."),
    ("nncp", "NNCP", "Structural features minus near-duplicates (|r| > 0.95), into the ANN: the "
                     "first paper's comparison method."),
]
ABLATION = [
    ("all", "A+B+C", "All three categories (the All-Features ANN)."),
    ("cat_A", "A", "Structural only."),
    ("cat_B", "B", "Textual only."),
    ("cat_C", "C", "Evolutionary only."),
    ("cat_AB", "A+B", "Structural and textual."),
    ("cat_AC", "A+C", "Structural and evolutionary."),
    ("cat_BC", "B+C", "Textual and evolutionary."),
]
SENSITIVITY = [
    ("b010", "β = 0.1", "Size weight 0.1 (accuracy matters more)."),
    ("b050", "β = 0.5 (default)", "The default size weight, round 11's GA-ANN."),
    ("b100", "β = 1.0", "Size weight 1.0 (smaller subsets rewarded more)."),
    ("p20", "Population 20", "Default β, population 20 instead of 10."),
]


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _r(v):
    return None if v is None else round(float(v), 4)


@lru_cache(maxsize=1)
def load() -> dict:
    d21 = config.RESULTS_DIR / "lab_v21"
    d22 = config.RESULTS_DIR / "lab_v22"
    repos, ablation, sensitivity, missing = [], [], [], []
    for name in REPOS:
        lang, url = REPO_META[name]
        r11 = _load(d21 / ("%s12mOF_s42_lab.json" % name))
        if r11 is None:
            missing.append("lab_v21/%s" % name)
            continue
        arms = r11["arms"]
        r2 = {k: _r(arms[k]["r2_fold_mean"]) if k in arms else None for k, _, _ in ARMS}
        sp = {k: _r(arms[k].get("ranking", {}).get("spearman")) if k in arms else None
              for k, _, _ in ARMS}
        cap = {k: _r(arms[k].get("ranking", {}).get("recall_at_20_pct_effort")) if k in arms else None
               for k, _, _ in ARMS}
        winner = max((k for k in r2 if r2[k] is not None), key=lambda k: r2[k])
        f0 = r11["folds"][0] if r11.get("folds") else {}
        fold_r2 = {k: [_r(f.get("r2", {}).get(k)) for f in r11.get("folds", [])] for k, _, _ in ARMS}
        repos.append({
            "name": name, "language": lang, "url": url, "n_rows": r11["n_rows"],
            "n_features": r11["n_features"], "r2": r2, "spearman": sp, "capture20": cap,
            "winner": winner, "ga_wins": winner == "ga_robust",
            "ga_features": f0.get("ga_robust_features", []),
            "ga_k": float(r11.get("mean_n_selected", {}).get("ga_robust", len(f0.get("ga_robust_features", [])))),
            "screened": f0.get("screened", []), "fold_r2": fold_r2,
        })
        abl = _load(d22 / ("%s12mOF_abl_s42_lab.json" % name))
        if abl is None:
            missing.append("lab_v22/%s abl" % name)
        else:
            ar = {k: _r(abl["arms"][k]["r2_fold_mean"]) if k in abl["arms"] else None
                  for k, _, _ in ABLATION}
            best = max((k for k in ar if ar[k] is not None), key=lambda k: ar[k])
            ablation.append({"name": name, "language": lang, "r2": ar, "best": best})
        settings = {"b050": {"r2": r2["ga_robust"],
                             "k": float(r11.get("mean_n_selected", {}).get("ga_robust", 0))}}
        for key, arm in (("b010", "ga_acc"), ("b100", "ga_acc"), ("p20", "ga_robust")):
            d = _load(d22 / ("%s12mOF_%s_s42_lab.json" % (name, key)))
            if d is None or arm not in d.get("arms", {}):
                missing.append("lab_v22/%s %s" % (name, key))
                settings[key] = {"r2": None, "k": None}
            else:
                settings[key] = {"r2": _r(d["arms"][arm]["r2_fold_mean"]),
                                 "k": float(d.get("mean_n_selected", {}).get(arm, 0))}
        sensitivity.append({"name": name, "language": lang, "settings": settings})

    def mean_of(key, arm):
        vals = [r[key][arm] for r in repos if r[key][arm] is not None]
        return round(mean(vals), 4) if vals else None

    def median_of(key, arm):
        vals = [r[key][arm] for r in repos if r[key][arm] is not None]
        return round(median(vals), 4) if vals else None

    wins = []
    for k, label, _ in ARMS[1:]:
        w = l = t = 0
        diffs = []
        for r in repos:
            g, o = r["r2"]["ga_robust"], r["r2"][k]
            if g is None or o is None:
                continue
            diffs.append(g - o)
            if abs(g - o) < 1e-9:
                t += 1
            elif g > o:
                w += 1
            else:
                l += 1
        wins.append({"arm": k, "ga_wins": w, "ga_losses": l, "ties": t,
                     "mean_diff": round(mean(diffs), 4) if diffs else 0.0})
    best_counts = {k: sum(1 for r in repos if r["winner"] == k) for k, _, _ in ARMS}

    feats = list(ORIG19)
    matrix = [[int(f in r["ga_features"]) for r in repos] for f in feats]
    heat = {"features": feats, "labels": [LABEL[f] for f in feats],
            "categories": [CATEGORY[f] for f in feats], "repos": [r["name"] for r in repos],
            "matrix": matrix, "frequency": [sum(row) for row in matrix]}

    abl_mean = {}
    for k, _, _ in ABLATION:
        vals = [a["r2"][k] for a in ablation if a["r2"][k] is not None]
        if vals:
            abl_mean[k] = round(mean(vals), 4)
    sens_mean = {}
    for k, _, _ in SENSITIVITY:
        rs = [s["settings"][k]["r2"] for s in sensitivity if s["settings"][k]["r2"] is not None]
        ks = [s["settings"][k]["k"] for s in sensitivity if s["settings"][k]["k"] is not None]
        if rs:
            sens_mean[k] = {"r2": round(mean(rs), 4), "k": round(mean(ks), 2) if ks else None}

    cfg = {}
    first = _load(d21 / ("%s12mOF_s42_lab.json" % REPOS[0]))
    if first:
        cfg = first.get("config", {})
    return {
        "arms": [{"key": k, "label": l, "description": d} for k, l, d in ARMS],
        "repos": repos,
        "mean_r2": {k: mean_of("r2", k) for k, _, _ in ARMS if mean_of("r2", k) is not None},
        "median_r2": {k: median_of("r2", k) for k, _, _ in ARMS if median_of("r2", k) is not None},
        "mean_spearman": {k: mean_of("spearman", k) for k, _, _ in ARMS
                          if mean_of("spearman", k) is not None},
        "mean_capture20": {k: mean_of("capture20", k) for k, _, _ in ARMS
                           if mean_of("capture20", k) is not None},
        "wins": wins, "best_counts": best_counts,
        "mean_ga_k": round(mean([r["ga_k"] for r in repos]), 2) if repos else 0.0,
        "mean_features_available": round(mean([r["n_features"] for r in repos]), 2) if repos else 0.0,
        "ablation_arms": [{"key": k, "label": l, "description": d} for k, l, d in ABLATION],
        "ablation": ablation, "ablation_mean": abl_mean,
        "ablation_best_counts": {k: sum(1 for a in ablation if a["best"] == k) for k, _, _ in ABLATION},
        "sensitivity_settings": [{"key": k, "label": l, "description": d} for k, l, d in SENSITIVITY],
        "sensitivity": sensitivity, "sensitivity_mean": sens_mean,
        "heatmap": heat,
        "protocol": {
            "round": "Round 11 (comparison) and round 12 (ablation, sensitivity)",
            "selection": "Non-nested: screening, GA, random subset, NNCP filter and every tuning "
                         "search ran once on all rows; the fixed choices were then scored by "
                         "5-fold CV with honest early stopping.",
            "folds": cfg.get("n_outer", 5), "seed": cfg.get("base_seed", 42),
            "ga": {"population": cfg.get("rga_pop", 10), "generations": cfg.get("rga_gens", 8),
                   "search_seeds": cfg.get("rga_search_seeds", 2),
                   "playoff_seeds": cfg.get("rga_playoff_seeds", 3),
                   "playoff_top": cfg.get("rga_playoff_top", 8),
                   "screen_keep": cfg.get("screen_keep", 14)},
            "tune_trials": cfg.get("tune_trials", 10), "n_ensemble": cfg.get("n_ensemble", 5),
            "metric": "R² averaged over the 5 outer folds (fold-mean R²)",
            "label": "commits touching the file in the 12 months after the snapshot",
            "source_files": "results/lab_v21/*12mOF_s42_lab.json, results/lab_v22/*12mOF_*_s42_lab.json",
        },
        "missing": missing,
    }
