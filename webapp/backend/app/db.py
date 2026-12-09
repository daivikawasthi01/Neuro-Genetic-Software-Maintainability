"""SQLite (or Postgres) persistence through SQLAlchemy 2.0.

The API process and the job processes both write here, so SQLite runs in WAL
mode with a busy timeout and every write is a short transaction.
"""
from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        create_engine, event, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app import config


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


engine = create_engine(config.DB_URL, future=True,
                       connect_args={"check_same_thread": False, "timeout": 30}
                       if config.DB_URL.startswith("sqlite") else {})

if config.DB_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


class Base(DeclarativeBase):
    pass


class Repository(Base):
    __tablename__ = "repository"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(String(300), unique=True, index=True)
    owner: Mapped[str] = mapped_column(String(100))
    name: Mapped[str] = mapped_column(String(100))
    default_branch: Mapped[str | None] = mapped_column(String(200), nullable=True)
    language: Mapped[str | None] = mapped_column(String(50), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    stars: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Analysis(Base):
    __tablename__ = "analysis"
    id: Mapped[str] = mapped_column(String(32), primary_key=True,
                                    default=lambda: uuid.uuid4().hex[:12])
    repository_id: Mapped[int] = mapped_column(ForeignKey("repository.id"), index=True)
    url: Mapped[str] = mapped_column(String(300))
    owner: Mapped[str] = mapped_column(String(100))
    name: Mapped[str] = mapped_column(String(100))
    branch: Mapped[str | None] = mapped_column(String(200), nullable=True)
    commit_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    as_of: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_months: Mapped[int] = mapped_column(Integer, default=12)
    mode: Mapped[str] = mapped_column(String(10), default="quick")
    settings_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stages_json: Mapped[str] = mapped_column(Text, default="[]")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    pipeline_version: Mapped[str] = mapped_column(String(16), default=config.PIPELINE_VERSION)
    cache_key: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_results: Mapped[bool] = mapped_column(Boolean, default=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    is_example: Mapped[bool] = mapped_column(Boolean, default=False)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)

    @property
    def settings(self) -> dict:
        return json.loads(self.settings_json or "{}")

    @property
    def stages(self) -> list:
        return json.loads(self.stages_json or "[]")

    @property
    def summary(self) -> dict | None:
        return json.loads(self.summary_json) if self.summary_json else None


class FilePrediction(Base):
    __tablename__ = "file_prediction"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analysis.id", ondelete="CASCADE"),
                                             index=True)
    path: Mapped[str] = mapped_column(String(600))
    folder: Mapped[str] = mapped_column(String(600))
    language: Mapped[str] = mapped_column(String(20))
    loc: Mapped[float] = mapped_column(Float, default=0)
    predicted: Mapped[float] = mapped_column(Float)
    rank: Mapped[int] = mapped_column(Integer)
    percentile: Mapped[float] = mapped_column(Float)      # 100 = riskiest
    top_pct: Mapped[float] = mapped_column(Float, default=100.0)   # rank / n * 100
    band: Mapped[str] = mapped_column(String(10))
    actual_last_year: Mapped[float] = mapped_column(Float, default=0)
    trend: Mapped[str] = mapped_column(String(5), default="flat")
    driver: Mapped[str | None] = mapped_column(String(60), nullable=True)
    driver_effect: Mapped[float | None] = mapped_column(Float, nullable=True)
    authors_12m: Mapped[int] = mapped_column(Integer, default=0)
    features_json: Mapped[str] = mapped_column(Text, default="{}")
    shap_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    history_json: Mapped[str] = mapped_column(Text, default="[]")
    similar_json: Mapped[str] = mapped_column(Text, default="[]")

    __table_args__ = (Index("ix_fp_analysis_rank", "analysis_id", "rank"),
                      Index("ix_fp_analysis_path", "analysis_id", "path"))


class Artifact(Base):
    """JSON blobs per analysis: model card, backtest, insights."""
    __tablename__ = "artifact"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analysis.id", ondelete="CASCADE"),
                                             index=True)
    kind: Mapped[str] = mapped_column(String(32))
    data_json: Mapped[str] = mapped_column(Text)


class Event(Base):
    __tablename__ = "event"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analysis.id", ondelete="CASCADE"),
                                             index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    kind: Mapped[str] = mapped_column(String(16))
    data_json: Mapped[str] = mapped_column(Text, default="{}")


def init_db() -> None:
    Base.metadata.create_all(engine)


@contextmanager
def session_scope():
    s: Session = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def get_session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def put_artifact(s: Session, analysis_id: str, kind: str, data) -> None:
    old = s.scalars(select(Artifact).where(Artifact.analysis_id == analysis_id,
                                           Artifact.kind == kind)).first()
    blob = dumps(data)
    if old:
        old.data_json = blob
    else:
        s.add(Artifact(analysis_id=analysis_id, kind=kind, data_json=blob))


def get_artifact(s: Session, analysis_id: str, kind: str):
    a = s.scalars(select(Artifact).where(Artifact.analysis_id == analysis_id,
                                         Artifact.kind == kind)).first()
    return json.loads(a.data_json) if a else None


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(type(o))


def jsonable(o):
    """Recursively turn numpy scalars/arrays into Python values and NaN/inf into None,
    so every stored blob is valid JSON for a browser."""
    import math
    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, datetime):
        return o.isoformat()
    return o


def dumps(data) -> str:
    return json.dumps(jsonable(data), default=_json_default, allow_nan=False)
