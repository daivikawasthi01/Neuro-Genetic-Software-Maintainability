"""/api/v1/health, /api/v1/features and /api/v1/research."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import config, schemas
from app.db import Analysis, get_session
from services.features import feature_info

router = APIRouter(prefix="/api/v1", tags=["meta"])


@router.get("/health", response_model=schemas.Health)
def health(s: Session = Depends(get_session)):
    return {"status": "ok", "version": config.PIPELINE_VERSION,
            "pipeline_version": config.PIPELINE_VERSION,
            "queued": s.query(Analysis).filter(Analysis.status == "queued").count(),
            "running": s.query(Analysis).filter(Analysis.status == "running").count(),
            "embedded_worker": bool(config.EMBEDDED_WORKER)}


@router.get("/features", response_model=list[schemas.FeatureInfo])
def features():
    return feature_info()


@router.get("/research", response_model=schemas.Research, tags=["research"])
def research():
    from services.research import load
    data = load()
    if not data["repos"]:
        raise HTTPException(404, "The thesis result files were not found under %s."
                            % config.RESULTS_DIR)
    return data
