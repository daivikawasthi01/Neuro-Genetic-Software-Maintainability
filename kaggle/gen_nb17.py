"""Lab round 6: context features + older-snapshot training rows.

Every repository is mined at its predicted snapshot (as in round 5, now with
the nine context features) and at up to four older snapshots spaced six
months apart, each of whose label windows closes before the predicted
snapshot begins. Two lab runs per dataset, on identical test rows:
  <tag>F   predicted snapshot only        -> effect of the new features
  <tag>FS  plus the older rows (training) -> effect of the extra rows
Arms: GA + ANN, all-features ANN, XGBoost, random forest, persistence.
"""
import json
import os
import shutil

DS, USER = "rohitkumarsingh007/ngm-src-v8", "rohitkumarsingh007"
AS_OF = "2026-09-01T00:00:00+00:00"
ARMS = "all,ga_robust,xgb,rf,persistence"
N_OLDER, STEP = 4, 6

# The commits round 5 actually mined (read from its caches), so the
# predicted-snapshot rows are identical and runs pair with round 5.
PINS = {
    "pandas": ("https://github.com/pandas-dev/pandas", "000a8ab6631a0c3f7273fa4549947d159dcff90d"),
    "sqlalchemy": ("https://github.com/sqlalchemy/sqlalchemy", "934c55201b9dce67cef6ad805b2fe833f7415abd"),
    "vitest": ("https://github.com/vitest-dev/vitest", "5c95521730bbc58ab20052f7ff807c29a8fbeb65"),
    "scrapy": ("https://github.com/scrapy/scrapy", "be7bdc4cd16644018fa56ef3503dce86744fa6d5"),
    "zod": ("https://github.com/colinhacks/zod", "d40c329910436e528d3c26cb1b9179e05abebf05"),
    "pydantic": ("https://github.com/pydantic/pydantic", "0edb9347fad19f29452037d8fc47331cd2c0a096"),
    "rxjs": ("https://github.com/ReactiveX/rxjs", "54796b38a57e6309f9861e174737479bb3f63f61"),
    "commons-io": ("https://github.com/apache/commons-io", "59b09cf2327fd789372181b189a04ae16c7b5203"),
    "caffeine": ("https://github.com/ben-manes/caffeine", "212864f9a45a6521653dc16165d1c0d016d10e04"),
}
# balanced by round-5 row counts (both windows of a repo share one clone)
BATCHES = {
    "v14-a": ["caffeine", "zod"],
    "v14-b": ["vitest"],
    "v14-c": ["pandas", "rxjs"],
    "v14-d": ["commons-io", "scrapy"],
    "v14-e": ["sqlalchemy", "pydantic"],
}

SETUP = r'''import os, shutil, glob
WORK = "/kaggle/working/btp"
os.makedirs(WORK, exist_ok=True)
roots = sorted(glob.glob("/kaggle/input/*"))
def find_one(pat):
    hits = [p for r in roots for p in glob.glob(os.path.join(r, pat), recursive=True)]
    if not hits:
        raise FileNotFoundError(pat + " not under /kaggle/input")
    return hits[0]
shutil.copytree(os.path.dirname(find_one("**/ann_model.py")), os.path.join(WORK, "src"), dirs_exist_ok=True)
shutil.copytree(os.path.dirname(find_one("**/mine_window.py")), os.path.join(WORK, "scripts"), dirs_exist_ok=True)
os.chdir(WORK)
os.makedirs("results/mined", exist_ok=True); os.makedirs("data", exist_ok=True)
def has(path, *toks):
    s = open(path, encoding="utf-8").read()
    for t in toks:
        assert t in s, "%s stale: missing %s" % (path, t)
has("src/ann_model.py", "SNAPSHOT_COLUMN", "def snapshot_aware", "def honest_stopping", "PRED_CAP_FACTOR")
has("src/lab.py", "extra_csv", "_inner_splits")
has("src/nested_cv.py", "age=age, names=names")
has("src/process_metrics.py", "CONTEXT_FEATURES", "class SnapshotContext")
has("scripts/mine_window.py", "before_as_of", "with_context")
has("src/data_collector.py", "window_end", "exclude_pattern")
assert os.path.exists("src/snapshots.py"), "src/snapshots.py missing"
print("guards ok")
'''

DEPS = r'''import importlib, subprocess, sys
for mod, pkg in [("optuna", "optuna==3.6.2"), ("xgboost", "xgboost"), ("git", "GitPython"),
                 ("radon", "radon"), ("tree_sitter", "tree_sitter>=0.25"),
                 ("tree_sitter_python", "tree_sitter_python"), ("tree_sitter_java", "tree_sitter_java"),
                 ("tree_sitter_typescript", "tree_sitter_typescript"),
                 ("tree_sitter_c_sharp", "tree_sitter_c_sharp")]:
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
print("deps ok")
'''

RUN = r'''import json, os, subprocess, sys, time, contextlib, io, shutil
os.chdir("/kaggle/working/btp"); sys.path.insert(0, "/kaggle/working/btp")
DEADLINE = time.time() + 11 * 3600
env = dict(os.environ, NEURO_WORKERS="4", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
           NEURO_HONEST_STOP="1", LAB_DEADLINE=str(DEADLINE))
import pandas as pd
from datetime import datetime
from dateutil.relativedelta import relativedelta
from src.preprocess import preprocess_dataset
from src.feature_construction import construct
from src.snapshots import align_extra
ARMS, AS_OF, N_OLDER, STEP = "__ARMS__", "__AS_OF__", __N_OLDER__, __STEP__
REPOS = __REPOS__

def mine(name, url, commit, as_of, months, out, older):
    cmd = [sys.executable, "scripts/mine_window.py", "--name", name, "--url", url,
           "--as-of", as_of, "--months", str(months), "--out", out,
           "--repos-dir", "/kaggle/temp/repos", "--context"]
    if commit:
        cmd += ["--commit", commit]
    if older:
        cmd += ["--before-as-of"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for l in r.stdout.splitlines():
        if not l.strip().startswith("[") and ("rows |" in l or " @ " in l or "WARNING" in l):
            print("   ", l.strip(), flush=True)
    if r.returncode or not os.path.exists(out):
        print("    mine failed:", (r.stderr.strip().splitlines() or ["?"])[-1][:200], flush=True)
        return None
    shutil.copy(out, "results/mined/")
    return pd.read_csv(out)

def lab(clean, out, extra=None):
    if time.time() > DEADLINE - 1800:
        print("   ", out, "SKIPPED: deadline", flush=True); return
    cmd = [sys.executable, "-m", "src.lab", "--dataset", clean, "--output", out, "--arms", ARMS,
           "--rga-pop", "10", "--rga-gens", "8", "--rga-search-seeds", "2", "--rga-playoff-seeds", "3",
           "--rga-playoff-top", "8", "--screen-keep", "14", "--tune-trials", "10", "--xgb-trials", "25",
           "--n-ensemble", "5", "--seed", "42"]
    if extra:
        cmd += ["--extra-train", extra]
    s = time.perf_counter()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        tail = (tail + [line])[-40:]
        if line.startswith("  fold") or "older-snapshot" in line or "_clean.csv" in line:
            print("   ", line.rstrip(), flush=True)
    p.wait()
    print("    %s exit %d  %.1f min" % (os.path.basename(out), p.returncode, (time.perf_counter() - s) / 60), flush=True)
    if p.returncode:
        print("".join(tail))
    if os.path.exists(out):
        d = json.load(open(out))
        print("      " + "  ".join("%s %+.3f" % (a, m["r2_fold_mean"]) for a, m in d["arms"].items()), flush=True)

boundary = datetime.fromisoformat(AS_OF)
for name, url, commit in REPOS:
    for months in (12, 24):
        tag = "%s%dm" % (name, months)
        print("\n==", tag, flush=True)
        if time.time() > DEADLINE - 2400:
            print("   SKIPPED: deadline", flush=True); continue
        main = mine(name, url, commit, AS_OF, months, "data/%s_dataset.csv" % tag, False)
        if main is None or len(main) < 30:
            continue
        older = []
        for k in range(1, N_OLDER + 1):
            a = (boundary - relativedelta(months=months + STEP * (k - 1))).isoformat()
            o = mine(name, url, commit, a, months, "data/%s_s%d_dataset.csv" % (tag, k), True)
            if o is not None and len(o) >= 20:
                older.append((k, o))
        construct(main).to_csv("data/%s_fc.csv" % tag, index=False)
        clean = "data/%s_fc_clean.csv" % tag
        with contextlib.redirect_stdout(io.StringIO()):
            cdf = preprocess_dataset("data/%s_fc.csv" % tag, clean)
        lab(clean, "results/%sF_fc_s42_lab.json" % tag)
        if older:
            extra = align_extra(cdf, older)
            ex = "data/%s_extra.csv" % tag
            extra.to_csv(ex, index=False)
            print("    older snapshots %s -> %d rows" % ([k for k, _ in older], len(extra)), flush=True)
            lab(clean, "results/%sFS_fc_s42_lab.json" % tag, ex)
        else:
            print("    no usable older snapshot", flush=True)
'''

COLLECT = r'''import glob, os, shutil
os.chdir("/kaggle/working/btp")
print(sorted(glob.glob("results/**/*.json", recursive=True)))
shutil.make_archive("/kaggle/working/lab___TAG__", "zip", "results")
'''


def cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(tag, repos):
    run = (RUN.replace("__ARMS__", ARMS).replace("__AS_OF__", AS_OF)
           .replace("__N_OLDER__", str(N_OLDER)).replace("__STEP__", str(STEP))
           .replace("__REPOS__", repr([(r, PINS[r][0], PINS[r][1]) for r in repos])))
    cells = [cell(SETUP), cell(DEPS), cell(run), cell(COLLECT.replace("__TAG__", tag.replace("-", "_")))]
    for i, c in enumerate(cells):
        compile("".join(c["source"]), "%s-%d" % (tag, i), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = "nb17_%s" % tag
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    json.dump(nb, open("%s/ngm-%s.ipynb" % (d, tag), "w", encoding="utf-8"), indent=1)
    json.dump({"id": "%s/ngm-%s" % (USER, tag), "title": "ngm-%s" % tag,
               "code_file": "ngm-%s.ipynb" % tag, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [DS], "competition_sources": [], "kernel_sources": []},
              open("%s/kernel-metadata.json" % d, "w", encoding="utf-8"), indent=1)
    print("built ngm-%s" % tag)


for tag, repos in BATCHES.items():
    build(tag, repos)
