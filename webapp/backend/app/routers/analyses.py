"""/api/v1/preflight, /api/v1/analyses/... and /api/v1/compare."""
from __future__ import annotations

import asyncio
import csv
import io
import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app import config, schemas
from app.db import Analysis, Event, FilePrediction, SessionLocal, get_artifact, get_session
from services import analyses as svc
from services import github

router = APIRouter(prefix="/api/v1", tags=["analyses"])

SORTABLE = {"rank": FilePrediction.rank, "predicted": FilePrediction.predicted,
            "path": FilePrediction.path, "folder": FilePrediction.folder,
            "language": FilePrediction.language, "loc": FilePrediction.loc,
            "actual_last_year": FilePrediction.actual_last_year,
            "percentile": FilePrediction.percentile, "driver": FilePrediction.driver,
            "trend": FilePrediction.trend}


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _get(s: Session, analysis_id: str) -> Analysis:
    a = s.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found.")
    return a


def _require_results(a: Analysis) -> None:
    if not a.has_results:
        raise HTTPException(409, "This analysis has no results yet (status: %s)." % a.status)


# --- preflight & create ---------------------------------------------------------------
@router.post("/preflight", response_model=schemas.PreflightResponse)
def preflight(body: schemas.PreflightRequest, s: Session = Depends(get_session)):
    try:
        pre = github.preflight(body.url, body.branch, body.window_months)
    except github.PreflightError as e:
        raise HTTPException(422, str(e))
    # would a Quick run with default settings hit the cache?
    probe = schemas.AnalysisCreate(url=pre["url"], branch=pre["branch"],
                                   window_months=body.window_months)
    hit = svc.find_cached(s, svc.cache_key(pre["url"], pre["head_sha"], probe))
    pre["cached_analysis_id"] = hit.id if hit else None
    return pre


@router.post("/analyses", response_model=schemas.AnalysisOut)
def create_analysis(body: schemas.AnalysisCreate, request: Request, response: Response,
                    s: Session = Depends(get_session)):
    try:
        pre = github.preflight(body.url, body.branch, body.window_months)
    except github.PreflightError as e:
        raise HTTPException(422, str(e))
    if not pre["ok"]:
        raise HTTPException(422, " ".join(pre["errors"]))
    if not body.force:
        hit = svc.find_cached(s, svc.cache_key(pre["url"], pre["head_sha"], body))
        if hit is not None:
            return svc.to_out(s, hit, cached=True)
    ip = _client_ip(request)
    active = s.query(Analysis).filter(Analysis.client_ip == ip,
                                      Analysis.status.in_(("queued", "running"))).count()
    if active >= config.MAX_ACTIVE_PER_IP:
        raise HTTPException(429, "You already have %d analyses queued or running. Wait for one "
                                 "to finish." % active)
    if not svc.limiter.allow(ip, config.RATE_LIMIT_PER_HOUR):
        raise HTTPException(429, "Too many analyses started from this address in the last hour.")
    a = svc.create(s, pre, body, ip)
    s.commit()
    response.status_code = 201
    return svc.to_out(s, a)


@router.get("/analyses", response_model=list[schemas.AnalysisListItem])
def list_analyses(limit: int = Query(50, ge=1, le=500), status: Optional[str] = None,
                  repo: Optional[str] = None, ids: Optional[str] = None,
                  s: Session = Depends(get_session)):
    q = select(Analysis).order_by(Analysis.created_at.desc())
    if status:
        q = q.where(Analysis.status.in_(status.split(",")))
    if repo:
        owner, _, name = repo.partition("/")
        q = q.where(func.lower(Analysis.owner) == owner.lower(),
                    func.lower(Analysis.name) == name.lower())
    if ids:
        q = q.where(Analysis.id.in_([i for i in ids.split(",") if i][:200]))
    return [svc.to_list_item(a) for a in s.scalars(q.limit(limit))]


@router.get("/examples", response_model=list[schemas.ExampleRepo])
def examples(s: Session = Depends(get_session)):
    out = []
    for owner, name, lang, blurb in svc.EXAMPLES:
        a = s.scalars(select(Analysis).where(func.lower(Analysis.owner) == owner.lower(),
                                             func.lower(Analysis.name) == name.lower(),
                                             Analysis.status == "done")
                      .order_by(Analysis.is_example.desc(), Analysis.finished_at.desc())).first()
        summ = (a.summary or {}) if a else {}
        out.append({"owner": owner, "name": name, "url": github.canonical_url(owner, name),
                    "language": lang, "blurb": blurb, "analysis_id": a.id if a else None,
                    "trust_grade": (summ.get("trust") or {}).get("grade"),
                    "n_files": summ.get("n_files")})
    return out


@router.get("/analyses/{analysis_id}", response_model=schemas.AnalysisOut)
def get_analysis(analysis_id: str, s: Session = Depends(get_session)):
    return svc.to_out(s, _get(s, analysis_id))


@router.post("/analyses/{analysis_id}/cancel", response_model=schemas.AnalysisOut)
def cancel(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    if a.status == "queued":
        a.status = "cancelled"
        a.cancel_requested = True
        a.error = "Cancelled before it started."
        s.add(Event(analysis_id=a.id, kind="done", data_json=json.dumps({"status": "cancelled"})))
    elif a.status == "running":
        a.cancel_requested = True
        s.add(Event(analysis_id=a.id, kind="log",
                    data_json=json.dumps({"level": "warning", "msg": "Cancel requested."})))
    s.commit()
    return svc.to_out(s, a)


@router.post("/analyses/{analysis_id}/retry", response_model=schemas.AnalysisOut)
def retry(analysis_id: str, request: Request, s: Session = Depends(get_session)):
    """Queue a fresh run with the same settings (after a failure or cancel)."""
    a = _get(s, analysis_id)
    if a.status in ("queued", "running"):
        raise HTTPException(409, "This analysis is still %s." % a.status)
    st = a.settings
    body = schemas.AnalysisCreate(url=a.url, branch=a.branch, window_months=a.window_months,
                                  mode=a.mode, ga_population=st.get("ga_population", 10),
                                  ga_generations=st.get("ga_generations", 8),
                                  seed=st.get("seed", 42), as_of=st.get("as_of"))
    try:
        pre = github.preflight(a.url, a.branch, a.window_months)
    except github.PreflightError as e:
        raise HTTPException(422, str(e))
    if not pre["ok"]:
        raise HTTPException(422, " ".join(pre["errors"]))
    new = svc.create(s, pre, body, _client_ip(request), is_example=a.is_example)
    s.commit()
    return svc.to_out(s, new)


# --- progress stream --------------------------------------------------------------------
@router.get("/analyses/{analysis_id}/events")
async def events(analysis_id: str, request: Request, after: int = 0):
    """Server-sent events: stage changes, GA generations and log lines, replayed from
    `after` (or the Last-Event-ID header) and then followed until the job ends."""
    with SessionLocal() as s:
        _get(s, analysis_id)
    last = int(request.headers.get("last-event-id") or after or 0)

    async def stream():
        nonlocal last
        idle_after_end = 0
        while True:
            if await request.is_disconnected():
                break
            with SessionLocal() as s:
                rows = s.scalars(select(Event).where(Event.analysis_id == analysis_id,
                                                     Event.id > last)
                                 .order_by(Event.id).limit(500)).all()
                a = s.get(Analysis, analysis_id)
                status = a.status if a else "failed"
                payload = [(e.id, e.kind, e.data_json, svc.iso(e.ts)) for e in rows]
                snap = {"status": status, "progress": a.progress if a else 0,
                        "stage": a.stage if a else None}
            for eid, kind, data, ts in payload:
                last = eid
                d = json.loads(data)
                d["ts"] = ts
                yield {"id": str(eid), "event": kind, "data": json.dumps(d)}
            if status in ("done", "failed", "cancelled") and not payload:
                idle_after_end += 1
                if idle_after_end >= 2:
                    yield {"event": "end", "data": json.dumps(snap)}
                    break
            await asyncio.sleep(0.25 if payload else 0.75)

    return EventSourceResponse(stream(), ping=15)


@router.get("/analyses/{analysis_id}/log")
def job_log(analysis_id: str, s: Session = Depends(get_session), limit: int = 500):
    """Replay of the event log (for clients without SSE)."""
    _get(s, analysis_id)
    rows = s.scalars(select(Event).where(Event.analysis_id == analysis_id)
                     .order_by(Event.id.desc()).limit(limit)).all()
    return [{"id": e.id, "kind": e.kind, "ts": svc.iso(e.ts), **json.loads(e.data_json)}
            for e in reversed(rows)]


# --- results ------------------------------------------------------------------------------
def _file_query(analysis_id, q, band, language, folder, driver, trend):
    stmt = select(FilePrediction).where(FilePrediction.analysis_id == analysis_id)
    if q:
        esc = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        stmt = stmt.where(FilePrediction.path.ilike("%" + esc + "%", escape="\\"))
    if band:
        stmt = stmt.where(FilePrediction.band.in_(band.split(",")))
    if language:
        stmt = stmt.where(FilePrediction.language.in_(language.split(",")))
    if folder:
        conds = []
        for f in folder.split(","):
            conds += [FilePrediction.folder == f, FilePrediction.folder.like(f + "/%")]
        stmt = stmt.where(or_(*conds))
    if driver:
        stmt = stmt.where(FilePrediction.driver.in_(driver.split(",")))
    if trend:
        stmt = stmt.where(FilePrediction.trend.in_(trend.split(",")))
    return stmt


def _facets(s: Session, analysis_id: str) -> dict:
    def count(col):
        rows = s.execute(select(col, func.count()).where(FilePrediction.analysis_id == analysis_id)
                         .group_by(col).order_by(func.count().desc())).all()
        return [{"name": r[0] or "", "count": r[1]} for r in rows]
    from services.present import area_of
    areas: dict[str, int] = {}
    for (folder,) in s.execute(select(FilePrediction.folder)
                               .where(FilePrediction.analysis_id == analysis_id)):
        k = area_of(folder + "/x")
        areas[k] = areas.get(k, 0) + 1
    order = {"critical": 0, "high": 1, "moderate": 2, "low": 3}
    bands = sorted(count(FilePrediction.band), key=lambda r: order.get(r["name"], 9))
    return {"bands": bands, "languages": count(FilePrediction.language),
            "folders": sorted([{"name": k, "count": v} for k, v in areas.items()],
                              key=lambda r: -r["count"]),
            "drivers": count(FilePrediction.driver)}


@router.get("/analyses/{analysis_id}/files", response_model=schemas.FilePage)
def files(analysis_id: str, offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=20000),
          sort: str = "rank", order: Literal["asc", "desc"] = "asc", q: Optional[str] = None,
          band: Optional[str] = None, language: Optional[str] = None,
          folder: Optional[str] = None, driver: Optional[str] = None,
          trend: Optional[str] = None, facets: bool = False, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    col = SORTABLE.get(sort)
    if col is None:
        raise HTTPException(422, "Cannot sort by %r." % sort)
    stmt = _file_query(analysis_id, q, band, language, folder, driver, trend)
    total = s.scalar(select(func.count()).select_from(stmt.subquery()))
    total_all = s.scalar(select(func.count()).where(FilePrediction.analysis_id == analysis_id))
    stmt = stmt.order_by(col.desc() if order == "desc" else col.asc(), FilePrediction.rank)
    rows = s.scalars(stmt.offset(offset).limit(limit)).all()
    return {"total": total, "total_all": total_all, "offset": offset, "limit": limit,
            "items": [svc.file_row(f) for f in rows],
            "facets": _facets(s, analysis_id) if facets else None}


@router.get("/analyses/{analysis_id}/file", response_model=schemas.FileDetail)
def file_detail_q(analysis_id: str, path: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    f = s.scalars(select(FilePrediction).where(FilePrediction.analysis_id == analysis_id,
                                               FilePrediction.path == path)).first()
    if f is None:
        raise HTTPException(404, "File not found in this analysis.")
    return svc.file_detail(s, a, f)


@router.get("/analyses/{analysis_id}/files/{path:path}", response_model=schemas.FileDetail)
def file_detail(analysis_id: str, path: str, s: Session = Depends(get_session)):
    return file_detail_q(analysis_id, path, s)


@router.get("/analyses/{analysis_id}/overview", response_model=schemas.Overview)
def overview(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    ov = get_artifact(s, analysis_id, "overview") or {}
    return {**ov, "summary": a.summary}


@router.get("/analyses/{analysis_id}/treemap", response_model=schemas.TreeNode)
def treemap(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    return get_artifact(s, analysis_id, "treemap")


@router.get("/analyses/{analysis_id}/model", response_model=schemas.ModelCard)
def model_card(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    return get_artifact(s, analysis_id, "model_card")


@router.get("/analyses/{analysis_id}/backtest", response_model=schemas.Backtest)
def backtest(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    return get_artifact(s, analysis_id, "backtest") or {"available": False,
                                                         "reason": "No backtest was run."}


# --- exports -------------------------------------------------------------------------------
CSV_COLUMNS = ["rank", "path", "folder", "language", "loc", "predicted", "percentile", "top_pct",
               "band", "actual_last_year", "trend", "driver_label", "driver_effect"]


@router.get("/analyses/{analysis_id}/export.csv")
def export_csv(analysis_id: str, q: Optional[str] = None, band: Optional[str] = None,
               language: Optional[str] = None, folder: Optional[str] = None,
               driver: Optional[str] = None, trend: Optional[str] = None,
               paths: Optional[str] = None, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    stmt = _file_query(analysis_id, q, band, language, folder, driver, trend)
    if paths:
        stmt = stmt.where(FilePrediction.path.in_(paths.split("\n")))
    rows = s.scalars(stmt.order_by(FilePrediction.rank)).all()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CSV_COLUMNS)
    for f in rows:
        r = svc.file_row(f)
        w.writerow([r[c] if c not in ("predicted", "driver_effect") or r[c] is None
                    else round(r[c], 3) for c in CSV_COLUMNS])
    name = "changeradar_%s_%s.csv" % (a.name, a.id)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="%s"' % name})


def _full_json(s: Session, a: Analysis) -> dict:
    rows = s.scalars(select(FilePrediction).where(FilePrediction.analysis_id == a.id)
                     .order_by(FilePrediction.rank)).all()
    files = []
    for f in rows:
        r = svc.file_row(f)
        r["features"] = json.loads(f.features_json or "{}")
        r["shap"] = json.loads(f.shap_json) if f.shap_json else None
        r["history_24m"] = json.loads(f.history_json or "[]")
        r["authors_12m"] = f.authors_12m
        files.append(r)
    return {"analysis": svc.to_out(s, a), "model": get_artifact(s, a.id, "model_card"),
            "backtest": get_artifact(s, a.id, "backtest"),
            "overview": get_artifact(s, a.id, "overview"), "files": files}


@router.get("/analyses/{analysis_id}/export.json")
def export_json(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    from app.db import dumps
    name = "changeradar_%s_%s.json" % (a.name, a.id)
    return Response(dumps(_full_json(s, a)), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="%s"' % name})


@router.get("/analyses/{analysis_id}/export.pdf")
def export_pdf(analysis_id: str, s: Session = Depends(get_session)):
    a = _get(s, analysis_id)
    _require_results(a)
    from services.report_pdf import build_pdf
    pdf = build_pdf(_full_json(s, a), get_artifact(s, a.id, "treemap"))
    name = "changeradar_%s_%s.pdf" % (a.name, a.id)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="%s"' % name})


@router.get("/analyses/{analysis_id}/badge.svg")
def badge(analysis_id: str, s: Session = Depends(get_session)):
    """README badge: the share of files holding half of the predicted change."""
    a = _get(s, analysis_id)
    _require_results(a)
    rows = [p for (p,) in s.execute(select(FilePrediction.predicted)
                                    .where(FilePrediction.analysis_id == analysis_id)
                                    .order_by(FilePrediction.predicted.desc()))]
    total = sum(rows) or 1.0
    acc, k = 0.0, 0
    for k, p in enumerate(rows, 1):
        acc += p
        if acc >= total / 2:
            break
    share = 100.0 * k / max(1, len(rows))
    text = "%.0f%% of files hold 50%% of predicted change" % share
    from services.report_pdf import badge_svg
    return Response(badge_svg("ChangeRadar", text), media_type="image/svg+xml",
                    headers={"Cache-Control": "max-age=3600"})


# --- compare -------------------------------------------------------------------------------
@router.get("/compare", response_model=schemas.CompareOut)
def compare(a: str, b: str, s: Session = Depends(get_session)):
    from services.compare import compare as do_compare
    A, B = _get(s, a), _get(s, b)
    _require_results(A)
    _require_results(B)
    return do_compare(s, A, B)
