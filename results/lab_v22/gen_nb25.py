"""Round 12: the first paper's RQ2 (ablation) and RQ4 (sensitivity), round-11 protocol.

Same 27 one-year repos, same 19 original features, same folds (seed 42), same
non-nested selection (--selection full) and honest stopping as round 11.

  RQ2  ablation: the ANN on each feature category and pair -- cat_A (structural),
       cat_B (textual), cat_C (evolutionary), cat_AB, cat_AC, cat_BC -- plus `all`
       (= A+B+C, and a check that it reproduces round 11). Each uses the `all`
       arm's hyperparameters, as the first paper did, so only the inputs differ.
       -> results/<tag>OF_abl_s42_lab.json
  RQ4  sensitivity of the GA: the size weight beta in 0.1 and 1.0 (round 11 is
       0.5; alpha and beta only matter through their ratio, so beta covers both)
       and population 20 (round 11 is 10).
       -> results/<tag>OF_b010_s42_lab.json, OF_b100_..., OF_p20_...

    python gen_nb25.py            # the 5 real notebooks, nb25_v22-a..e
    python gen_nb25.py canary     # one tiny notebook to check every job type first
"""
import json
import os
import runpy
import shutil
import sys

ns22 = runpy.run_path("C:/Users/Dell/kgl/gen_nb22.py", run_name="gen22")
USER, DS = ns22["USER"], ns22["DS"]

SETUP = ns22["SETUP"]
old_guard = 'has("src/lab.py", "FIRST_PAPER_ARMS", "random_subset", "xgb_ga", "nncp")'
assert SETUP.count(old_guard) == 1
SETUP = SETUP.replace(old_guard, 'has("src/lab.py", "FULL_OK_ARMS", "*CAT_ARMS}", "--selection", '
                                 '"--ga-acc-beta")')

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
# round 11's exact settings; a job's extra arguments come later and override
BASE = ["--rga-pop", "10", "--rga-gens", "8", "--rga-search-seeds", "2", "--rga-playoff-seeds", "3",
        "--rga-playoff-top", "8", "--screen-keep", "14", "--tune-trials", "10",
        "--xgb-trials", "25", "--n-ensemble", "5", "--seed", "42", "--selection", "full"]
TINY = __TINY__

def dataset(tag):
    # identical to round 11: the 19 original features, then preprocess
    clean = "data/%s_O_clean.csv" % tag
    if not os.path.exists(clean):
        raw = pd.read_csv("data/%s_dataset.csv" % tag)
        keep = ["file_name"] + ORIG19 + [c for c in ("recent_commit_frequency", "loc", "target_bug_fixes",
                                                      "target_maintenance_effort") if c in raw.columns]
        raw[keep].to_csv("data/%s_O.csv" % tag, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            preprocess_dataset("data/%s_O.csv" % tag, clean)
    return clean

def lab(tag, arms, suffix, extra):
    if time.time() > DEADLINE - 1800:
        print(tag, suffix, "SKIPPED: deadline", flush=True); return
    out = "results/%s%s_s42_lab.json" % (tag, suffix)
    cmd = ([sys.executable, "-m", "src.lab", "--dataset", dataset(tag), "--output", out, "--arms", arms]
           + BASE + list(extra) + list(TINY))
    s = time.perf_counter()
    print("==", tag, suffix, arms, " ".join(extra), flush=True)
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
        print("      " + "  ".join("%s %+.3f" % (a, m["r2_fold_mean"]) for a, m in d["arms"].items()), flush=True)

ABL = "all,cat_A,cat_B,cat_C,cat_AB,cat_AC,cat_BC"
SENS = [("ga_acc", "OF_b010", ["--ga-acc-beta", "0.1"]),
        ("ga_acc", "OF_b100", ["--ga-acc-beta", "1.0"]),
        ("ga_robust", "OF_p20", ["--rga-pop", "20"])]
TAGS = __TAGS__
for tag in TAGS:                       # RQ2 first: cheap, no GA
    lab(tag, ABL, "OF_abl", [])
for tag in TAGS:                       # then RQ4
    for arms, suffix, extra in SENS:
        lab(tag, arms, suffix, extra)
'''


def cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(tag, tags, tiny):
    run = RUN.replace("__TAGS__", repr(tags)).replace("__TINY__", repr(tiny))
    cells = [cell(SETUP), cell(ns22["DEPS"]), cell(run),
             cell(ns22["COLLECT"].replace("__TAG__", tag.replace("-", "_")))]
    for i, c in enumerate(cells):
        compile("".join(c["source"]), "%s-%d" % (tag, i), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = "nb25_%s" % tag
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    json.dump(nb, open("%s/ngm-%s.ipynb" % (d, tag), "w", encoding="utf-8"), indent=1)
    json.dump({"id": "%s/ngm-%s" % (USER, tag), "title": "ngm-%s" % tag,
               "code_file": "ngm-%s.ipynb" % tag, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [DS], "competition_sources": [], "kernel_sources": []},
              open("%s/kernel-metadata.json" % d, "w", encoding="utf-8"), indent=1)
    print("built ngm-%s: %s" % (tag, tags))


if len(sys.argv) > 1 and sys.argv[1] == "canary":
    # every job type once, tiny settings, smallest repo: catches a crash in minutes
    size = ns22["size"]
    small = min(size, key=size.get) + "12m"
    build("v22-canary", [small], ["--n-outer", "2", "--rga-pop", "4", "--rga-gens", "2",
                                   "--rga-search-seeds", "1", "--rga-playoff-seeds", "1",
                                   "--rga-playoff-top", "2", "--tune-trials", "1", "--n-ensemble", "1"])
else:
    for k, v in ns22["BATCHES"].items():   # round 11's row-balanced split of the 27 repos
        build(k.replace("v19", "v22"), v, [])
