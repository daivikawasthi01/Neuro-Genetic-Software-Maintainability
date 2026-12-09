"""Figures for main_v2.tex, from stored result files only (no training).

    python -I results/paper18/make_figures.py        (from the repo root)
    -> figures/paper18/*.pdf (for LaTeX) and *.png (previews)

Palette (validated, light mode, all-pairs): blue #257de0, orange #f47230, aqua #00b894;
neutral greys for context. Every figure carries a legend or direct labels.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "figures", "paper18")
os.makedirs(OUT, exist_ok=True)
R = lambda *p: os.path.join(ROOT, "results", *p)  # noqa: E731

import sys  # noqa: E402

sys.path.insert(0, ROOT)
from src.constants import CATEGORY_A_STRUCTURAL, CATEGORY_B_TEXTUAL, CATEGORY_C_EVOLUTIONARY  # noqa: E402
from src.process_metrics import CONTEXT_FEATURES, PROCESS_FEATURES  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
PAPER18 = ["apollo-client", "caffeine", "commons-io", "commons-lang", "dask", "hono", "mockito", "nlog",
           "npgsql", "pandas", "poetry", "pydantic", "query", "rxjs", "scrapy", "textual", "typeorm", "vite"]
C_ORIG = [c for c in CATEGORY_C_EVOLUTIONARY if c not in PROCESS_FEATURES + CONTEXT_FEATURES]
ORIG19 = CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL + C_ORIG

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def load(pattern, strip):
    return {os.path.basename(p).replace(strip, ""): json.load(open(p)) for p in glob.glob(pattern)}


def fm(j, arm):
    return float(np.mean([f["r2"][arm] for f in j["folds"] if arm in f["r2"]]))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", name)


r11 = load(R("lab_v21", "*12mOF_s42_lab.json"), "12mOF_s42_lab.json")
abl = load(R("lab_v22", "*12mOF_abl_s42_lab.json"), "12mOF_abl_s42_lab.json")
b010 = load(R("lab_v22", "*12mOF_b010_s42_lab.json"), "12mOF_b010_s42_lab.json")
b100 = load(R("lab_v22", "*12mOF_b100_s42_lab.json"), "12mOF_b100_s42_lab.json")
p20 = load(R("lab_v22", "*12mOF_p20_s42_lab.json"), "12mOF_p20_s42_lab.json")
curves = json.load(open(R("lab_v23", "ga_curves.json")))

# ---------------------------------------------------------------- Fig 1: GA-ANN vs All-Features
ga = {n: fm(r11[n], "ga_robust") for n in PAPER18}
al = {n: fm(r11[n], "all") for n in PAPER18}
order = sorted(PAPER18, key=lambda n: ga[n] - al[n])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
y = np.arange(len(order))
for i, n in enumerate(order):
    ax.plot([al[n], ga[n]], [i, i], color=CONTEXT, lw=2, solid_capstyle="round", zorder=1)
ax.scatter([al[n] for n in order], y, s=34, color=ORANGE, edgecolor="white", lw=1.2, zorder=2,
           label="All-Features ANN (all features)")
ax.scatter([ga[n] for n in order], y, s=34, color=BLUE, edgecolor="white", lw=1.2, zorder=3,
           label="GA-ANN (%.1f features on average)" % np.mean(
               [r11[n]["mean_n_selected"]["ga_robust"] for n in PAPER18]))
for i, n in enumerate(order):
    d = ga[n] - al[n]
    ax.text(max(ga[n], al[n]) + 0.015, i, "%+.3f" % d, va="center", fontsize=7.5,
            color=INK if d > 0 else INK2)
ax.set_yticks(y, order)
ax.set_xlabel("Fold-mean $R^2$ (5-fold CV)")
ax.set_xlim(0, 1.0)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, handletextpad=0.2)
save(fig, "fig_rq1_dumbbell")

# ---------------------------------------------------------------- Fig 2: mean R2 of the five arms
ARMS = [("ga_robust", "GA-ANN"), ("xgb_ga", "XGB-GA"), ("all", "All-Features ANN"),
        ("random_subset", "Random-Subset ANN"), ("nncp", "NNCP-style ANN")]
vals = {a: [fm(r11[n], a) for n in PAPER18] for a, _ in ARMS}
fig, ax = plt.subplots(figsize=(5.6, 2.4))
srt = sorted(ARMS, key=lambda t: np.mean(vals[t[0]]))
for i, (a, lbl) in enumerate(srt):
    v = np.array(vals[a])
    ax.barh(i, v.mean(), height=0.56, color=BLUE if a == "ga_robust" else CONTEXT, zorder=2)
    jit = (np.random.default_rng(i).random(len(v)) - 0.5) * 0.3
    ax.scatter(np.clip(v, -0.05, None), i + jit, s=7, color=INK2, alpha=0.55, lw=0, zorder=3)
    ax.text(v.mean() + 0.01, i + 0.30, "%.3f" % v.mean(), fontsize=7.5, color=INK, va="bottom")
ax.set_yticks(range(len(srt)), [lbl for _, lbl in srt])
ax.set_xlim(-0.05, 1.0)
ax.set_xlabel("Fold-mean $R^2$  (bar = mean over 18 repositories; dots = repositories)")
ax.grid(axis="y", visible=False)
fig.text(0.01, -0.13, "One NNCP-style value below -0.05 is drawn at the axis edge (textual, -0.63).",
         fontsize=7, color=INK2)
save(fig, "fig_rq1_means")

# ---------------------------------------------------------------- Fig 3: ablation
AB = [("all", "A+B+C"), ("cat_AC", "A+C"), ("cat_BC", "B+C"), ("cat_AB", "A+B"), ("cat_C", "C"),
      ("cat_A", "A"), ("cat_B", "B")]
av = {a: [fm(abl[n], a) for n in PAPER18] for a, _ in AB}
fig, ax = plt.subplots(figsize=(5.6, 2.9))
srt = sorted(AB, key=lambda t: np.mean(av[t[0]]))
for i, (a, lbl) in enumerate(srt):
    v = np.array(av[a])
    ax.barh(i, v.mean(), height=0.56, color=BLUE if a == "all" else CONTEXT, zorder=2)
    jit = (np.random.default_rng(10 + i).random(len(v)) - 0.5) * 0.3
    ax.scatter(np.clip(v, -0.1, None), i + jit, s=7, color=INK2, alpha=0.55, lw=0, zorder=3)
    ax.text(v.mean() + 0.01, i + 0.30, "%.3f" % v.mean(), fontsize=7.5, color=INK, va="bottom")
ax.set_yticks(range(len(srt)), [lbl for _, lbl in srt])
ax.set_xlim(-0.1, 1.0)
ax.set_xlabel("Fold-mean $R^2$  (bar = mean over 18 repositories; dots = repositories)")
ax.grid(axis="y", visible=False)
fig.text(0.01, -0.06, "A = structural, B = textual, C = evolutionary. One value below -0.1 is drawn at "
         "the axis edge (textual, A only: -0.63).", fontsize=7, color=INK2)
save(fig, "fig_rq2_ablation")

# ---------------------------------------------------------------- Fig 4: selection heatmap
LABEL = {"avg_cyclomatic_complexity": "cyclomatic complexity", "halstead_volume": "Halstead volume",
         "halstead_effort": "Halstead effort", "depth_of_inheritance_tree": "inheritance depth",
         "number_of_methods_per_class": "methods per class",
         "weighted_methods_per_class": "weighted methods/class", "nesting_depth": "nesting depth",
         "class_coupling": "class coupling", "comment_density": "comment density",
         "whitespace_ratio": "whitespace ratio", "docstring_presence": "docstring presence",
         "avg_identifier_length": "identifier length", "code_duplication_pct": "duplication %",
         "commit_frequency": "commit count", "author_count": "author count",
         "bug_fix_ratio": "bug-fix ratio", "code_age_days": "code age",
         "code_churn": "code churn", "added_deleted_ratio": "added/deleted ratio"}
M = np.zeros((len(ORIG19), len(PAPER18)))          # 0 filtered out, 1 available, 2 selected
for j, n in enumerate(PAPER18):
    sel = set(r11[n]["folds"][0]["ga_robust_features"])
    for i, f in enumerate(ORIG19):
        M[i, j] = 2 if f in sel else (1 if f in r11[n]["features"] else 0)
from matplotlib.colors import ListedColormap  # noqa: E402
fig, ax = plt.subplots(figsize=(6.4, 5.0))
ax.imshow(M, cmap=ListedColormap(["#ffffff", "#ececec", BLUE]), vmin=0, vmax=2, aspect="auto")
for i in range(len(ORIG19)):
    for j in range(len(PAPER18)):
        if M[i, j] == 0:
            ax.plot(j, i, marker="x", ms=3.5, color=CONTEXT, mew=0.8)
ax.set_xticks(range(len(PAPER18)), PAPER18, rotation=60, ha="right", fontsize=7)
cnt = (M == 2).sum(1)
ax.set_yticks(range(len(ORIG19)), ["%s (%d)" % (LABEL[f], c) for f, c in zip(ORIG19, cnt)], fontsize=7)
ax.set_xticks(np.arange(-0.5, len(PAPER18)), minor=True)
ax.set_yticks(np.arange(-0.5, len(ORIG19)), minor=True)
ax.grid(which="minor", color="white", lw=1.5)
ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)
for y0, txt in ((7.5, None), (12.5, None)):
    ax.axhline(y0, color=INK2, lw=0.8)
for yc, txt in ((3.5, "A  Structural"), (10, "B  Textual"), (15.5, "C  Evolutionary")):
    ax.text(len(PAPER18) - 0.3, yc, txt, rotation=270, va="center", ha="left", fontsize=7.5, color=INK)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="selected by the GA"),
                   Patch(facecolor="#ececec", label="available, not selected"),
                   Patch(facecolor="white", edgecolor=CONTEXT, label="removed by |r| > 0.95 filter (x)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, fontsize=7)
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "fig_rq3_selection")

# ---------------------------------------------------------------- Fig 5: sensitivity (two panels)
SET = [("beta 0.1", b010, "ga_acc"), ("beta 0.5\n(default)", r11, "ga_robust"),
       ("beta 1.0", b100, "ga_acc"), ("pop 20", p20, "ga_robust")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5))
for k, (lbl, D, arm) in enumerate(SET):
    r = np.array([fm(D[n], arm) for n in PAPER18])
    kk = np.array([D[n]["mean_n_selected"][arm] for n in PAPER18])
    for ax, v in ((a1, r), (a2, kk)):
        jit = (np.random.default_rng(20 + k).random(len(v)) - 0.5) * 0.25
        ax.scatter(k + jit, v, s=8, color=CONTEXT, lw=0, zorder=2)
        ax.plot([k - 0.28, k + 0.28], [v.mean()] * 2, color=BLUE, lw=2.2, solid_capstyle="round", zorder=3)
        ax.text(k + 0.31, v.mean(), ("%.3f" if ax is a1 else "%.1f") % v.mean(), fontsize=7, va="center",
                color=INK)
for ax, t in ((a1, "GA-ANN fold-mean $R^2$"), (a2, "Features selected ($k$)")):
    ax.set_xticks(range(len(SET)), [s[0] for s in SET], fontsize=7.5)
    ax.set_title(t, loc="left", fontsize=8.5, color=INK)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(SET) - 0.3)
a1.set_ylim(0, 0.95)
a2.set_ylim(0, 11)
fig.text(0.01, -0.04, "Line = mean over the 18 repositories; dots = repositories. Population 10 unless noted.",
         fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig_rq4_sensitivity")

# ---------------------------------------------------------------- Fig 6: convergence (two panels)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
g = np.arange(1, 9)
for n in PAPER18:
    a1.plot(g, curves[n]["cv_r2"], color=CONTEXT, lw=1, zorder=1)
    a2.plot(g, curves[n]["n_features"], color=CONTEXT, lw=1, zorder=1)
a1.plot(g, np.mean([curves[n]["cv_r2"] for n in PAPER18], 0), color=BLUE, lw=2.2, marker="o", ms=4,
        zorder=3)
a2.plot(g, np.mean([curves[n]["n_features"] for n in PAPER18], 0), color=BLUE, lw=2.2, marker="o", ms=4,
        zorder=3)
a1.set_title("Search CV $R^2$ of each generation's best subset", loc="left", fontsize=8.5, color=INK)
a2.set_title("Features in the best subset ($k$)", loc="left", fontsize=8.5, color=INK)
for ax in (a1, a2):
    ax.set_xlabel("Generation")
    ax.set_xticks(g)
    ax.grid(axis="x", visible=False)
a2.set_ylim(0, 11)
m = np.mean([curves[n]["cv_r2"] for n in PAPER18], 0)
from matplotlib.lines import Line2D  # noqa: E402
a1.legend(handles=[Line2D([], [], color=BLUE, lw=2.2, marker="o", ms=4, label="mean of 18"),
                   Line2D([], [], color=CONTEXT, lw=1, label="each repository")],
          loc="lower right", fontsize=7)
fig.text(0.01, -0.04, "Search CV $R^2$ is measured on the rows used for selection, so it exceeds the "
         "held-out $R^2$ reported in RQ1.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig_convergence")
