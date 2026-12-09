"""Round 11: rounds 10 and 9 again, NOT nested (lab.py --selection full).

The first paper's protocol: the screen, the GA, the random subset, the NNCP
filter and every Optuna search run once on all rows of a dataset; the fixed
masks and hyperparameters are then scored by the same 5 outer folds (seed 42).
Honest stopping is kept. Scores are optimistic and must be reported as
"features selected on the full dataset".

Jobs per notebook, main set first:
  19 original features, 27 one-year repos -> results/<tag>OF_s42_lab.json
  ~45 features, the 9 original repos      -> results/<tag>PF_fc_s42_lab.json
"""
import json
import os
import runpy
import shutil

ns22 = runpy.run_path("C:/Users/Dell/kgl/gen_nb22.py", run_name="gen22")
ns23 = runpy.run_path("C:/Users/Dell/kgl/gen_nb23.py", run_name="gen23")
USER, DS = ns22["USER"], ns22["DS"]
# user: follow the professor's review only -> the original 19 features, no 45-feature set
WITH_45 = False
FLAG_OLD, FLAG_NEW = '"--seed", "42"]', '"--seed", "42", "--selection", "full"]'

RUN_O = ns23["RUN"]
assert RUN_O.count(FLAG_OLD) == 1 and RUN_O.count('O_s42_lab.json') == 1
RUN_O = RUN_O.replace(FLAG_OLD, FLAG_NEW).replace('O_s42_lab.json', 'OF_s42_lab.json')

RUN_P = ns22["RUN"]
assert RUN_P.count(FLAG_OLD) == 1 and RUN_P.count('P_fc_s42_lab.json') == 1
RUN_P = RUN_P.replace(FLAG_OLD, FLAG_NEW).replace('P_fc_s42_lab.json', 'PF_fc_s42_lab.json')
# second cell of a notebook: keep the first cell's deadline
old_dl = 'DEADLINE = time.time() + 11 * 3600'
assert RUN_P.count(old_dl) == 1
RUN_P = RUN_P.replace(old_dl, 'DEADLINE = globals().get("DEADLINE") or (time.time() + 11 * 3600)')

SETUP = ns22["SETUP"]
old_guard = 'has("src/lab.py", "FIRST_PAPER_ARMS", "random_subset", "xgb_ga", "nncp")'
assert SETUP.count(old_guard) == 1
SETUP = SETUP.replace(old_guard, 'has("src/lab.py", "FIRST_PAPER_ARMS", "FULL_OK_ARMS", '
                                 '"--selection", "nncp")')

# balance: the 27 nineteen-feature jobs as round 10 split them, then the 9
# forty-five-feature jobs onto the lightest notebooks (cost ~ rows)
size, ORIG = ns22["size"], ns22["ORIG"]
o_jobs = {k.replace("v19", "v21"): v for k, v in ns22["BATCHES"].items()}
load = {k: sum(size[t[:-3]] for t in v) for k, v in o_jobs.items()}
p_jobs = {k: [] for k in o_jobs}
for r in sorted(ORIG, key=lambda r: -size[r]):
    t = min(load, key=load.get)
    p_jobs[t].append(r + "12m")
    load[t] += size[r]


def cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


for tag in o_jobs:
    cells = [cell(SETUP), cell(ns22["DEPS"]),
             cell(RUN_O.replace("__ARMS__", ns22["ARMS"]).replace("__TAGS__", repr(o_jobs[tag]))),
             *([cell(RUN_P.replace("__ARMS__", ns22["ARMS"]).replace("__TAGS__", repr(p_jobs[tag])))]
               if WITH_45 else []),
             cell(ns22["COLLECT"].replace("__TAG__", tag.replace("-", "_")))]
    for i, c in enumerate(cells):
        compile("".join(c["source"]), "%s-%d" % (tag, i), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = "nb24_%s" % tag
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    json.dump(nb, open("%s/ngm-%s.ipynb" % (d, tag), "w", encoding="utf-8"), indent=1)
    json.dump({"id": "%s/ngm-%s" % (USER, tag), "title": "ngm-%s" % tag,
               "code_file": "ngm-%s.ipynb" % tag, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [DS], "competition_sources": [], "kernel_sources": []},
              open("%s/kernel-metadata.json" % d, "w", encoding="utf-8"), indent=1)
    print("built ngm-%s: 19-feat %s%s" % (tag, o_jobs[tag], (" | 45-feat %s" % p_jobs[tag]) if WITH_45 else ""))
