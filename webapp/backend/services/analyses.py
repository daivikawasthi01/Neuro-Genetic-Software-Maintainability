"""Creating analyses, the cache key, and turning rows into API payloads."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config
from app.db import Analysis, FilePrediction, Repository, get_artifact
from services.events import initial_stages
from services.features import CATEGORY, DESCRIPTION, LABEL, ORIG19

EXAMPLES = [
    ("pydantic", "pydantic", "Python", "Data validation library used across the Python ecosystem."),
    ("python", "mypy", "Python", "The static type checker for Python."),
    ("apollographql", "apollo-client", "TypeScript", "GraphQL client for JavaScript apps."),
    ("TanStack", "query", "TypeScript", "Async state management for web apps."),
    ("mockito", "mockito", "Java", "The most popular Java mocking framework."),
    ("pandas-dev", "pandas", "Python", "Data analysis library (large: Full mode takes long)."),
]


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def cache_key(url: str, head_sha: str, body) -> str:
    parts = {"url": url.lower(), "sha": head_sha, "window": body.window_months, "mode": body.mode,
             "seed": body.seed, "as_of": body.as_of.isoformat() if body.as_of else None,
             "pipeline": config.PIPELINE_VERSION}
    if body.mode == "full":
        parts.update(pop=body.ga_population, gens=body.ga_generations)
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:40]


def find_cached(s: Session, key: str) -> Analysis | None:
    return s.scalars(select(Analysis).where(Analysis.cache_key == key,
                                            Analysis.status.in_(("done", "running", "queued")))
                     .order_by(Analysis.created_at.desc())).first()


def upsert_repository(s: Session, pre: dict) -> Repository:
    repo = s.scalars(select(Repository).where(Repository.url == pre["url"])).first()
    if repo is None:
        repo = Repository(url=pre["url"], owner=pre["owner"], name=pre["name"])
        s.add(repo)
    repo.default_branch = pre.get("default_branch")
    repo.language = pre.get("language")
    repo.description = pre.get("description")
    repo.stars = pre.get("stars")
    s.flush()
    return repo


def create(s: Session, pre: dict, body, client_ip: str | None, is_example: bool = False) -> Analysis:
    repo = upsert_repository(s, pre)
    settings = {"mode": body.mode, "window_months": body.window_months,
                "ga_population": body.ga_population, "ga_generations": body.ga_generations,
                "seed": body.seed, "as_of": body.as_of.isoformat() if body.as_of else None,
                "preflight": pre}
    a = Analysis(repository_id=repo.id, url=pre["url"], owner=pre["owner"], name=pre["name"],
                 branch=pre.get("branch"), window_months=body.window_months, mode=body.mode,
                 settings_json=json.dumps(settings), status="queued",
                 stages_json=json.dumps(initial_stages(body.mode)),
                 cache_key=cache_key(pre["url"], pre["head_sha"], body),
                 client_ip=client_ip, is_example=is_example)
    s.add(a)
    s.flush()
    return a


def queue_position(s: Session, a: Analysis) -> int | None:
    if a.status != "queued":
        return None
    return s.query(Analysis).filter(Analysis.status == "queued",
                                    Analysis.created_at < a.created_at).count() + 1


def to_out(s: Session, a: Analysis, cached: bool = False) -> dict:
    settings = dict(a.settings)
    settings.pop("preflight", None)
    return {
        "id": a.id, "url": a.url, "owner": a.owner, "name": a.name, "branch": a.branch,
        "commit_sha": a.commit_sha, "as_of": iso(a.as_of), "window_months": a.window_months,
        "mode": a.mode, "settings": settings, "status": a.status, "stage": a.stage,
        "progress": a.progress or 0.0, "stages": a.stages or initial_stages(a.mode),
        "error": a.error, "error_stage": a.error_stage, "created_at": iso(a.created_at),
        "started_at": iso(a.started_at), "finished_at": iso(a.finished_at),
        "pipeline_version": a.pipeline_version, "is_example": bool(a.is_example),
        "has_results": bool(a.has_results), "queue_position": queue_position(s, a),
        "summary": a.summary, "cached": cached,
    }


def to_list_item(a: Analysis) -> dict:
    summ = a.summary or {}
    pre = a.settings.get("preflight") or {}
    return {"id": a.id, "url": a.url, "owner": a.owner, "name": a.name, "mode": a.mode,
            "window_months": a.window_months, "status": a.status, "progress": a.progress or 0.0,
            "created_at": iso(a.created_at), "finished_at": iso(a.finished_at),
            "commit_sha": a.commit_sha, "as_of": iso(a.as_of), "is_example": bool(a.is_example),
            "trust_grade": (summ.get("trust") or {}).get("grade"), "n_files": summ.get("n_files"),
            "language": pre.get("language")}


def file_row(f: FilePrediction) -> dict:
    return {"path": f.path, "folder": f.folder, "language": f.language, "loc": f.loc,
            "predicted": f.predicted, "rank": f.rank, "percentile": f.percentile,
            "top_pct": f.top_pct, "band": f.band, "actual_last_year": f.actual_last_year,
            "trend": f.trend or "flat", "driver": f.driver,
            "driver_label": LABEL.get(f.driver) if f.driver else None,
            "driver_effect": f.driver_effect}


def file_detail(s: Session, a: Analysis, f: FilePrediction) -> dict:
    import bisect
    stats = get_artifact(s, a.id, "feature_stats") or {}
    card = get_artifact(s, a.id, "model_card") or {}
    months = get_artifact(s, a.id, "history_months") or []
    selected = set(card.get("selected_features", []))
    raw = json.loads(f.features_json or "{}")
    metrics = []
    for feat in ORIG19:
        st = stats.get(feat)
        if st is None or feat not in raw:
            continue
        q = st["quantiles"]
        v = raw[feat]
        lo, hi = bisect.bisect_left(q, v), bisect.bisect_right(q, v)
        pct = (lo + hi) / 2 / max(1, len(q) - 1) * 100
        metrics.append({"feature": feat, "label": LABEL[feat], "category": CATEGORY[feat],
                        "description": DESCRIPTION[feat], "value": v, "median": st["median"],
                        "p10": st["p10"], "p90": st["p90"], "min": st["min"], "max": st["max"],
                        "percentile": round(min(100.0, pct), 1), "selected": feat in selected})
    shap = json.loads(f.shap_json) if f.shap_json else None
    if shap:
        for it in shap["items"]:
            it["label"] = LABEL[it["feature"]]
            it["category"] = CATEGORY[it["feature"]]
        shap["items"].sort(key=lambda it: -abs(it["phi"]))
    ref = a.commit_sha or a.branch or "HEAD"
    return {**file_row(f), "github_url": "%s/blob/%s/%s" % (a.url, ref, f.path),
            "authors_12m": f.authors_12m, "shap": shap, "metrics": metrics,
            "history": json.loads(f.history_json or "[]"), "history_months": months,
            "similar": json.loads(f.similar_json or "[]")}


# --- rate limiting ----------------------------------------------------------------------
class RateLimiter:
    """Sliding one-hour window of created analyses per client IP (in memory)."""

    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, ip: str, limit: int) -> bool:
        now = time.time()
        with self._lock:
            q = self._hits[ip]
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self):
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()
