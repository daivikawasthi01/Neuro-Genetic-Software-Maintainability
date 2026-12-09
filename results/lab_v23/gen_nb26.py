"""Round 13: the GA's per-generation history on the 18 paper repos (convergence figure).

Round 11's exact protocol and settings (non-nested --selection full, 19 original
features, seed 42, pop 10, gens 8, 2 search seeds, playoff 3 x top 8, screen 14,
10 Optuna trials, ensemble 5), ga_robust arm only. lab.py now writes
fold['ga_robust_history'] and fold['ga_robust_search']. The selected features
and fold R2 should reproduce round 11 -- a reproducibility check for free.

    -> results/<tag>OF_gah_s42_lab.json
    python gen_nb26.py
"""
import json
import os
import runpy
import shutil

ns22 = runpy.run_path("C:/Users/Dell/kgl/gen_nb22.py", run_name="gen22")
USER, DS, size = ns22["USER"], ns22["DS"], ns22["size"]

SETUP = ns22["SETUP"]
old_guard = 'has("src/lab.py", "FIRST_PAPER_ARMS", "random_subset", "xgb_ga", "nncp")'
assert SETUP.count(old_guard) == 1
SETUP = SETUP.replace(old_guard, 'has("src/lab.py", "ga_robust_history", "--selection", "FULL_OK_ARMS")')

PAPER18 = ["apollo-client", "commons-lang", "mockito", "poetry", "vite", "caffeine", "hono", "npgsql",
           "pydantic", "query", "rxjs", "textual", "commons-io", "pandas", "scrapy", "nlog", "dask",
           "typeorm"]

RUN = r'''import json, os, subprocess, sys, time, contextlib, io
os.chdir("/kaggle/working/btp"); sys.path.insert(0, "/kaggle/working/btp")
DEADLINE = time.time() + 11 * 3600
env = dict(os.environ, NEURO_WORKERS="4", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
           NEURO_HONEST_STOP="1", LAB_DEADLINE=str(DEADLINE))
import pandas as pd
from src.preprocess import preprocess_dataset
from src.constants import CATEGORY_A_STRUCTURAL, CATEGORY_B_TEXTUAL, CATEGORY_C_EVOLUTIONARY
from src.process_metrics import PROCESS_FEATURES, CONTEXT_FEATURES
ORIG19 = (CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL
          + [c for c in CATEGORY_C_EVOLUTIONARY if c not in PROCESS_FEATURES + CONTEXT_FEATURES])
assert len(ORIG19) == 19, ORIG19
BASE = ["--rga-pop", "10", "--rga-gens", "8", "--rga-search-seeds", "2", "--rga-playoff-seeds", "3",
        "--rga-playoff-top", "8", "--screen-keep", "14", "--tune-trials", "10",
        "--xgb-trials", "25", "--n-ensemble", "5", "--seed", "42", "--selection", "full"]

def dataset(tag):
    clean = "data/%s_O_clean.csv" % tag
    if not os.path.exists(clean):
        raw = pd.read_csv("data/%s_dataset.csv" % tag)
        keep = ["file_name"] + ORIG19 + [c for c in ("recent_commit_frequency", "loc", "target_bug_fixes",
                                                      "target_maintenance_effort") if c in raw.columns]
        raw[keep].to_csv("data/%s_O.csv" % tag, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            preprocess_dataset("data/%s_O.csv" % tag, clean)
    return clean

TAGS = __TAGS__
for tag in TAGS:
    if time.time() > DEADLINE - 1800:
        print(tag, "SKIPPED: deadline", flush=True); continue
    out = "results/%sOF_gah_s42_lab.json" % tag
    cmd = [sys.executable, "-m", "src.lab", "--dataset", dataset(tag), "--output", out,
           "--arms", "ga_robust"] + BASE
    s = time.perf_counter()
    print("==", tag, flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        tail = (tail + [line])[-40:]
        if line.startswith("  fold") or "selection on ALL" in line:
            print("   ", line.rstrip(), flush=True)
    p.wait()
    print("    exit %d  %.1f min" % (p.returncode, (time.perf_counter() - s) / 60), flush=True)
    if p.returncode:
        print("".join(tail))
    if os.path.exists(out):
        d = json.load(open(out))
        h = d["folds"][0].get("ga_robust_history", [])
        print("      R2 %+.3f  gens %d  fitness %s" % (d["arms"]["ga_robust"]["r2_fold_mean"], len(h),
              " ".join("%.3f" % g["best_fitness"] for g in h)), flush=True)
'''


def cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(tag, tags):
    cells = [cell(SETUP), cell(ns22["DEPS"]), cell(RUN.replace("__TAGS__", repr(tags))),
             cell(ns22["COLLECT"].replace("__TAG__", tag.replace("-", "_")))]
    for i, c in enumerate(cells):
        compile("".join(c["source"]), "%s-%d" % (tag, i), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = "nb26_%s" % tag
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    json.dump(nb, open("%s/ngm-%s.ipynb" % (d, tag), "w", encoding="utf-8"), indent=1)
    json.dump({"id": "%s/ngm-%s" % (USER, tag), "title": "ngm-%s" % tag,
               "code_file": "ngm-%s.ipynb" % tag, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [DS], "competition_sources": [], "kernel_sources": []},
              open("%s/kernel-metadata.json" % d, "w", encoding="utf-8"), indent=1)
    print("built ngm-%s (%d rows): %s" % (tag, sum(size[t[:-3]] for t in tags), tags))


# 4 row-balanced batches, largest first (longest-processing-time rule)
bins = [[] for _ in range(4)]
for r in sorted(PAPER18, key=lambda r: -size[r]):
    min(bins, key=lambda b: sum(size[x] for x in b)).append(r)
for k, b in zip("abcd", bins):
    build("v23-" + k, [r + "12m" for r in b])
