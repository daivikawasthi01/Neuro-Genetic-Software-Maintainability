"""SQLite-backed job runner.

No Redis: the analysis table is the queue. The runner polls it, claims the
oldest queued analysis while fewer than MAX_RUNNING_JOBS run, and starts
`python -m worker.job <id>` as a separate process (own process group on Linux,
own console-less process on Windows). On every poll it also

  * reaps finished processes (a process that died without marking its analysis
    finished is recorded as failed),
  * kills the process tree of analyses whose cancel was requested,
  * kills jobs that exceeded JOB_TIMEOUT_S.

It runs as a thread inside the API (CR_EMBEDDED_WORKER=1, the default) or on its
own through worker/main.py.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from sqlalchemy import select

from app import config
from app.db import Analysis, Event, dumps, session_scope

log = logging.getLogger("changeradar.runner")
IS_WINDOWS = os.name == "nt"


def kill_tree(pid: int) -> None:
    """Kill a process and every process it started."""
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if IS_WINDOWS:
        r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True,
                           text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _now():
    return datetime.now(timezone.utc)


def _aware(dt):
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _event(s, analysis_id, kind, data):
    s.add(Event(analysis_id=analysis_id, kind=kind, data_json=dumps(data)))


class JobRunner:
    def __init__(self, max_running: int | None = None, poll: float | None = None):
        self.max_running = max_running or config.MAX_RUNNING_JOBS
        self.poll = poll or config.POLL_INTERVAL_S
        self.procs: dict[str, subprocess.Popen] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._recover_orphans()

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self.run_forever, name="changeradar-runner",
                                        daemon=True)
        self._thread.start()

    def stop(self, kill: bool = False) -> None:
        self._stop.set()
        if kill:
            for aid, p in list(self.procs.items()):
                kill_tree(p.pid)
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def run_forever(self) -> None:
        log.info("job runner started (max %d running)", self.max_running)
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:                         # never let the loop die
                log.exception("runner tick failed")
            self._stop.wait(self.poll)

    # -- one poll ----------------------------------------------------------------
    def tick(self) -> None:
        self._reap()
        self._enforce()
        self._claim()

    def _recover_orphans(self) -> None:
        """Analyses left 'running' by a previous server whose process is gone."""
        with session_scope() as s:
            for a in s.scalars(select(Analysis).where(Analysis.status == "running")):
                if not pid_alive(a.pid):
                    a.status = "failed"
                    a.error = "Interrupted: the server restarted while this analysis ran. Retry it."
                    a.error_stage = a.stage
                    a.finished_at = _now()
                    _event(s, a.id, "error", {"stage": a.stage, "message": a.error})

    def _reap(self) -> None:
        for aid, p in list(self.procs.items()):
            code = p.poll()
            if code is None:
                continue
            del self.procs[aid]
            with session_scope() as s:
                a = s.get(Analysis, aid)
                if a is not None and a.status == "running":
                    a.status = "failed"
                    a.error = ("The analysis process stopped unexpectedly (exit code %s). See "
                               "job.log in its storage folder." % code)
                    a.error_stage = a.stage
                    a.finished_at = _now()
                    _event(s, aid, "error", {"stage": a.stage, "message": a.error})
            log.info("job %s exited with %s", aid, code)

    def _enforce(self) -> None:
        now = _now()
        with session_scope() as s:
            running = list(s.scalars(select(Analysis).where(Analysis.status == "running")))
            for a in running:
                started = _aware(a.started_at) or now
                if (a.id not in self.procs and (now - started).total_seconds() > 30
                        and not a.cancel_requested and not pid_alive(a.pid)):
                    # started by an earlier runner and gone without finishing
                    a.status = "failed"
                    a.error = "The analysis process is gone (the server restarted?). Retry it."
                    a.error_stage = a.stage
                    a.finished_at = now
                    _event(s, a.id, "error", {"stage": a.stage, "message": a.error})
                    continue
                timed_out = (now - started).total_seconds() > config.JOB_TIMEOUT_S
                if not (a.cancel_requested or timed_out):
                    continue
                proc = self.procs.pop(a.id, None)
                pid = proc.pid if proc else a.pid
                if pid:
                    kill_tree(pid)
                    if proc:
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                if a.cancel_requested:
                    a.status = "cancelled"
                    a.error = "Cancelled."
                    _event(s, a.id, "done", {"status": "cancelled"})
                else:
                    a.status = "failed"
                    a.error = "Timed out after %d minutes." % (config.JOB_TIMEOUT_S // 60)
                    a.error_stage = a.stage
                    _event(s, a.id, "error", {"stage": a.stage, "message": a.error})
                a.finished_at = now
                self._cleanup(a.id)

    def _cleanup(self, aid: str) -> None:
        from services.mining import remove_clone
        remove_clone(config.STORAGE_DIR / "clones" / aid)

    def _claim(self) -> None:
        with session_scope() as s:
            n_running = s.query(Analysis).filter(Analysis.status == "running").count()
            if n_running >= self.max_running:
                return
            a = s.scalars(select(Analysis).where(Analysis.status == "queued")
                          .order_by(Analysis.created_at).limit(1)).first()
            if a is None:
                return
            if a.cancel_requested:
                a.status = "cancelled"
                a.finished_at = _now()
                return
            a.status = "running"
            a.started_at = _now()
            aid = a.id
        try:
            proc = self.launch(aid)
        except Exception as e:
            with session_scope() as s:
                a = s.get(Analysis, aid)
                a.status = "failed"
                a.error = "Could not start the analysis process: %s" % e
                a.finished_at = _now()
            return
        self.procs[aid] = proc
        with session_scope() as s:
            s.get(Analysis, aid).pid = proc.pid
            _event(s, aid, "log", {"level": "info", "msg": "Job started (process %d)." % proc.pid})

    @staticmethod
    def launch(aid: str) -> subprocess.Popen:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(config.BACKEND_DIR), str(config.REPO_ROOT)]
                                            + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        logf = open(config.analysis_dir(aid) / "job.log", "ab")
        kwargs = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                       | getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            kwargs["start_new_session"] = True
        try:
            return subprocess.Popen([sys.executable, "-m", "worker.job", aid],
                                    cwd=str(config.BACKEND_DIR), env=env, stdout=logf,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs)
        finally:
            logf.close()

    # -- helpers for tests -------------------------------------------------------------
    def wait_idle(self, timeout: float = 600) -> bool:
        """Tick until nothing is queued or running (tests and the seed script)."""
        end = time.time() + timeout
        while time.time() < end:
            self.tick()
            with session_scope() as s:
                busy = s.query(Analysis).filter(Analysis.status.in_(("queued", "running"))).count()
            if not busy and not self.procs:
                return True
            time.sleep(self.poll)
        return False
