"""Progress reporting from a job process: stage changes, GA generations and log lines.

Every call is one short transaction that inserts an Event row and updates the
analysis' stage summary, so the API (another process) can stream the events
and answer status requests without talking to the job.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from app.db import Analysis, Event, dumps, session_scope

STAGES = [
    ("preflight", "Pre-flight", 1),
    ("clone", "Clone", 8),
    ("mine_past", "Mine past snapshots", 18),
    ("mine_today", "Mine today", 8),
    ("select", "Select features", 14),
    ("tune", "Tune", 8),
    ("train", "Train", 8),
    ("predict", "Predict", 2),
    ("explain", "Explain", 3),
    ("validate", "Cross-validate", 12),
    ("backtest", "Backtest", 16),
    ("save", "Save results", 2),
]
STAGE_LABEL = {k: label for k, label, _ in STAGES}
_WEIGHT = {k: w for k, _, w in STAGES}


def initial_stages(mode: str) -> list[dict]:
    out = []
    for key, label, _ in STAGES:
        if key == "select":
            label = "Select features (GA)" if mode == "full" else "Select features (screening)"
        out.append({"key": key, "label": label, "status": "pending", "detail": None,
                    "seconds": None, "started": None})
    return out


class Reporter:
    def __init__(self, analysis_id: str):
        self.id = analysis_id
        with session_scope() as s:
            a = s.get(Analysis, analysis_id)
            self.stages = a.stages or initial_stages(a.mode)
        self._t0: dict[str, float] = {}
        self._partial = 0.0

    # -- low level -------------------------------------------------------------
    def _emit(self, kind: str, data: dict, **analysis_fields) -> None:
        with session_scope() as s:
            s.add(Event(analysis_id=self.id, kind=kind, data_json=dumps(data)))
            a = s.get(Analysis, self.id)
            if a is None:
                return
            for k, v in analysis_fields.items():
                setattr(a, k, v)

    def _progress(self) -> float:
        total = sum(_WEIGHT.values())
        done = sum(_WEIGHT[s["key"]] for s in self.stages if s["status"] in ("done", "skipped"))
        running = [s for s in self.stages if s["status"] == "running"]
        if running:
            done += _WEIGHT[running[0]["key"]] * min(0.95, max(0.0, self._partial))
        return round(min(1.0, done / total), 4)

    def _stage(self, key: str) -> dict:
        return next(s for s in self.stages if s["key"] == key)

    # -- public ----------------------------------------------------------------
    def start(self, key: str, detail: str | None = None) -> None:
        st = self._stage(key)
        st.update(status="running", detail=detail,
                  started=datetime.now(timezone.utc).isoformat())
        self._t0[key] = time.perf_counter()
        self._partial = 0.0
        self._emit("stage", {"stage": key, "status": "running", "detail": detail,
                             "label": st["label"]},
                   stage=key, stages_json=json.dumps(self.stages), progress=self._progress())

    def detail(self, key: str, detail: str, partial: float | None = None) -> None:
        st = self._stage(key)
        st["detail"] = detail
        if partial is not None:
            self._partial = partial
        self._emit("stage", {"stage": key, "status": st["status"], "detail": detail,
                             "label": st["label"], "partial": partial},
                   stages_json=json.dumps(self.stages), progress=self._progress())

    def done(self, key: str, detail: str | None = None) -> None:
        st = self._stage(key)
        secs = round(time.perf_counter() - self._t0.get(key, time.perf_counter()), 1)
        st.update(status="done", seconds=secs)
        if detail is not None:
            st["detail"] = detail
        self._partial = 0.0
        self._emit("stage", {"stage": key, "status": "done", "detail": st["detail"],
                             "seconds": secs, "label": st["label"]},
                   stages_json=json.dumps(self.stages), progress=self._progress())

    def skip(self, key: str, reason: str) -> None:
        st = self._stage(key)
        st.update(status="skipped", detail=reason, seconds=None)
        self._emit("stage", {"stage": key, "status": "skipped", "detail": reason,
                             "label": st["label"]},
                   stages_json=json.dumps(self.stages), progress=self._progress())

    def fail(self, key: str | None, message: str) -> None:
        if key:
            st = self._stage(key)
            secs = round(time.perf_counter() - self._t0.get(key, time.perf_counter()), 1)
            st.update(status="failed", detail=message, seconds=secs)
        self._emit("error", {"stage": key, "message": message},
                   status="failed", error=message, error_stage=key,
                   stages_json=json.dumps(self.stages),
                   finished_at=datetime.now(timezone.utc))

    def log(self, msg: str, level: str = "info") -> None:
        self._emit("log", {"level": level, "msg": msg})

    def ga(self, payload: dict) -> None:
        self._emit("ga", payload)

    def finish(self) -> None:
        self._emit("done", {"status": "done"}, status="done", progress=1.0, stage=None,
                   finished_at=datetime.now(timezone.utc), has_results=True,
                   stages_json=json.dumps(self.stages))

    @property
    def current(self) -> str | None:
        running = [s for s in self.stages if s["status"] == "running"]
        return running[0]["key"] if running else None
