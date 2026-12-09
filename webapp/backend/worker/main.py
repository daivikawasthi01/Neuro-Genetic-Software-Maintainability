"""Standalone job runner: `python -m worker.main` (the Docker `worker` service).

Polls the analysis table for queued jobs and runs each in its own process. Use
this when the API runs with CR_EMBEDDED_WORKER=0.
"""
from __future__ import annotations

import logging
import signal
import sys


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from app.db import init_db
    from worker.runner import JobRunner
    init_db()
    runner = JobRunner()

    def stop(*_):
        runner.stop()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    runner.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
