"""Run one analysis in this process: `python -m worker.job <analysis_id>`.

Started by the job runner as its own process, so the CPU-heavy GA never blocks
the API and a cancel can kill the whole process tree. The working directory is
the analysis' storage folder: src/ writes a few relative paths (Optuna's run
log, the default hyperparameter file it looks for), and they must land there,
never in the thesis repository.
"""
from __future__ import annotations

import os
import sys


def _clean_environment() -> None:
    """The thesis defaults, whatever the server's environment holds."""
    for k in ("NEURO_HYPERPARAMS_PATH", "NEURO_EMBED", "NEURO_LOSS", "NEURO_INPUT_TRANSFORM",
              "NEURO_LEARNER", "NEURO_BAG", "NEURO_REFIT", "NEURO_TARGET"):
        os.environ.pop(k, None)
    os.environ["NEURO_HONEST_STOP"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m worker.job <analysis_id>", file=sys.stderr)
        return 2
    analysis_id = argv[0]
    from app import config
    _clean_environment()
    os.environ["NEURO_WORKERS"] = str(config.TRAIN_WORKERS)
    workdir = config.analysis_dir(analysis_id)
    os.chdir(workdir)
    # never pick up a stale tuned-hyperparameter file
    assert not os.path.exists(os.path.join("data", "results", "best_hyperparams.json"))
    from services.pipeline import run_analysis
    run_analysis(analysis_id)
    return 0


if __name__ == "__main__":          # required: the GA's process pool spawns on Windows
    sys.exit(main())
