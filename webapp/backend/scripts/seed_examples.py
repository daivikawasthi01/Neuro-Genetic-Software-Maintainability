"""Pre-compute the example gallery (Home page) so the demo opens instantly.

    cd webapp/backend
    python -m scripts.seed_examples                 # Quick mode, every example
    python -m scripts.seed_examples --mode full --only pydantic,mockito

It calls the GitHub API (set CR_GITHUB_TOKEN to avoid the rate limit), queues
one analysis per example (marked is_example) and runs them one after another
through the normal job runner, so the API server does not need to be running.
Examples already computed for the current commit and settings are skipped.
This is heavy: run it on a capable machine, not as part of the tests.
"""
from __future__ import annotations

import argparse
import sys

from app.db import init_db, session_scope
from app.schemas import AnalysisCreate
from services import analyses as svc
from services import github


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("quick", "full"), default="quick")
    p.add_argument("--only", default="", help="comma-separated repo names")
    a = p.parse_args()
    init_db()
    only = {x.strip().lower() for x in a.only.split(",") if x.strip()}
    queued = []
    for owner, name, _lang, _blurb in svc.EXAMPLES:
        if only and name.lower() not in only:
            continue
        url = github.canonical_url(owner, name)
        try:
            pre = github.preflight(url)
        except github.PreflightError as e:
            print("skip %s: %s" % (url, e))
            continue
        if not pre["ok"]:
            print("skip %s: %s" % (url, " ".join(pre["errors"])))
            continue
        body = AnalysisCreate(url=url, mode=a.mode)
        with session_scope() as s:
            hit = svc.find_cached(s, svc.cache_key(pre["url"], pre["head_sha"], body))
            if hit is not None:
                hit.is_example = True
                print("cached %s -> %s (%s)" % (url, hit.id, hit.status))
                continue
            an = svc.create(s, pre, body, client_ip="seed", is_example=True)
            queued.append(an.id)
            print("queued %s -> %s" % (url, an.id))
    if queued:
        from worker.runner import JobRunner
        JobRunner().wait_idle(timeout=48 * 3600)
        with session_scope() as s:
            from app.db import Analysis
            for aid in queued:
                x = s.get(Analysis, aid)
                print("%s %s/%s: %s %s" % (aid, x.owner, x.name, x.status, x.error or ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
