"""FastAPI application: the API under /api/v1 and, when built, the frontend.

    uvicorn app.main:app --port 8000          (from webapp/backend)

With CR_EMBEDDED_WORKER=1 (default) the job runner runs as a thread in this
process; each analysis still runs in its own subprocess.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.db import init_db
from app.routers import analyses, meta

log = logging.getLogger("changeradar")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    runner = None
    if config.EMBEDDED_WORKER:
        from worker.runner import JobRunner
        runner = JobRunner()
        runner.start()
        app.state.runner = runner
    yield
    if runner is not None:
        runner.stop()


app = FastAPI(title="ChangeRadar API", version=config.PIPELINE_VERSION, lifespan=lifespan,
              description="Predicts which files of a GitHub repository will change most over the "
                          "next 12 months, trained on that repository's own history (GA + ANN).")
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.include_router(meta.router)
app.include_router(analyses.router)


@app.exception_handler(HTTPException)
async def _http_error(request, exc: HTTPException):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code,
                        headers=getattr(exc, "headers", None))


# --- the built frontend (single-command deployment) ----------------------------------------
_dist = config.FRONTEND_DIST
if (_dist / "index.html").exists():
    if (_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (_dist / full_path).resolve()
        if full_path and candidate.is_file() and _dist.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(_dist / "index.html", headers={"Cache-Control": "no-cache"})
