"""Round 10: round 9 again, restricted to the first paper's 19 original features.

8 structural + 5 textual + 6 evolutionary (src/constants minus the process
and context metrics added later); no constructed fc_ features. Same 27
one-year datasets, same arms, same seed and fold construction; the
correlation filter then runs on these 19 alone, as the first paper's did.
"""
import os
import runpy

ns = runpy.run_path("C:/Users/Dell/kgl/gen_nb22.py", run_name="gen22")  # builds nb22 dirs too (harmless)
RUN = ns["RUN"]
old = 'construct(pd.read_csv("data/%s_dataset.csv" % tag)).to_csv("data/%s_fc.csv" % tag, index=False)'
new = ('raw = pd.read_csv("data/%s_dataset.csv" % tag)\n'
       '    keep = ["file_name"] + ORIG19 + [c for c in ("recent_commit_frequency", "loc", "target_bug_fixes",\n'
       '                                                  "target_maintenance_effort") if c in raw.columns]\n'
       '    raw[keep].to_csv("data/%s_fc.csv" % tag, index=False)')
assert RUN.count(old) == 1
RUN = RUN.replace(old, new)
RUN = RUN.replace('out = "results/%sP_fc_s42_lab.json" % tag', 'out = "results/%sO_s42_lab.json" % tag')
RUN = RUN.replace('ARMS = "__ARMS__"', '''ARMS = "__ARMS__"
from src.constants import CATEGORY_A_STRUCTURAL, CATEGORY_B_TEXTUAL, CATEGORY_C_EVOLUTIONARY
from src.process_metrics import PROCESS_FEATURES, CONTEXT_FEATURES
ORIG19 = (CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL
          + [c for c in CATEGORY_C_EVOLUTIONARY if c not in PROCESS_FEATURES + CONTEXT_FEATURES])
assert len(ORIG19) == 19, ORIG19
print("original features:", ORIG19, flush=True)''')
assert "O_s42_lab.json" in RUN and "ORIG19" in RUN
ns["RUN"] = RUN

import json
import shutil


def cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


for tag22, tags in ns["BATCHES"].items():
    tag = tag22.replace("v19", "v20")
    cells = [cell(ns["SETUP"]), cell(ns["DEPS"]),
             cell(RUN.replace("__ARMS__", ns["ARMS"]).replace("__TAGS__", repr(tags))),
             cell(ns["COLLECT"].replace("__TAG__", tag.replace("-", "_")))]
    for i, c in enumerate(cells):
        compile("".join(c["source"]), "%s-%d" % (tag, i), "exec")
    nb = {"cells": cells, "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = "nb23_%s" % tag
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    json.dump(nb, open("%s/ngm-%s.ipynb" % (d, tag), "w", encoding="utf-8"), indent=1)
    json.dump({"id": "%s/ngm-%s" % (ns["USER"], tag), "title": "ngm-%s" % tag,
               "code_file": "ngm-%s.ipynb" % tag, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [ns["DS"]], "competition_sources": [], "kernel_sources": []},
              open("%s/kernel-metadata.json" % d, "w", encoding="utf-8"), indent=1)
    print("built ngm-%s: %s" % (tag, tags))
