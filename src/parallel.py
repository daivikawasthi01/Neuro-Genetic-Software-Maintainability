"""Process-pool helpers for the independent evaluations in the pipeline.

A run performs roughly 900 ANN evaluations per repository: the Optuna search,
the GA population, the baseline trials, the ablation combinations and the
paired statistics. Within each of those stages the individual evaluations do
not depend on one another, so they can run concurrently across cores.

Torch is configured for a single thread inside each worker. Letting several
worker processes each spawn their own thread pool oversubscribes the CPU and
is consistently slower than one thread per process.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor


def worker_count(reserve: int = 2) -> int:
    """Processes to use, leaving a couple of cores for the rest of the system."""
    override = os.environ.get("NEURO_WORKERS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    return max(1, (os.cpu_count() or 2) - reserve)


def _init_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def evaluate_masks(csv_file: str, masks: list, *, epochs: int, batch_size: int,
                   use_kfold: bool, split_seed: int, log_transform: bool,
                   workers: int | None = None) -> list:
    """Score a list of feature masks concurrently, preserving input order.

    Falls back to sequential evaluation when only one worker is available or
    when the pool cannot start, so a restricted environment still works.
    """
    n = workers if workers is not None else worker_count()
    if n <= 1 or len(masks) <= 1:
        return [_score_one((csv_file, m, epochs, batch_size, use_kfold,
                            split_seed, log_transform)) for m in masks]

    payload = [(csv_file, m, epochs, batch_size, use_kfold, split_seed,
                log_transform) for m in masks]
    try:
        with ProcessPoolExecutor(max_workers=min(n, len(masks)),
                                 initializer=_init_worker) as pool:
            return list(pool.map(_score_one, payload))
    except (OSError, RuntimeError, ImportError):
        return [_score_one(p) for p in payload]


def _score_one(args) -> float:
    """Module-level so it is picklable on Windows spawn semantics."""
    csv_file, mask, epochs, batch_size, use_kfold, split_seed, log_transform = args
    from src.ann_model import train_and_evaluate_ann
    return float(train_and_evaluate_ann(
        csv_file,
        feature_mask=list(mask),
        epochs=epochs,
        batch_size=batch_size,
        use_kfold=use_kfold,
        split_seed=split_seed,
        log_transform=log_transform,
    ))


def _score_job(job) -> float:
    """Score one (mask, seed) pair. Each trial carries its own split seed."""
    csv_file, mask, split_seed, epochs, log_transform, return_metrics = job
    from src.ann_model import train_and_evaluate_ann
    from src.reproducibility import seed_everything
    seed_everything(split_seed)
    out = train_and_evaluate_ann(
        csv_file,
        feature_mask=list(mask) if mask is not None else None,
        epochs=epochs,
        use_kfold=True,
        split_seed=split_seed,
        log_transform=log_transform,
        return_metrics=return_metrics,
    )
    return out


def evaluate_jobs(csv_file: str, jobs: list, *, epochs: int = 100,
                  log_transform: bool = True, return_metrics: bool = False,
                  workers: int | None = None) -> list:
    """Evaluate (mask, split_seed) pairs concurrently, preserving input order.

    Used by the baseline, ablation, statistics and NNCP stages, where every
    trial is independent. Each worker reseeds from its own split seed before
    training, so results match a sequential run trial for trial.
    """
    payload = [(csv_file, mask, seed, epochs, log_transform, return_metrics)
               for mask, seed in jobs]
    n = workers if workers is not None else worker_count()
    if n <= 1 or len(payload) <= 1:
        return [_score_job(p) for p in payload]
    try:
        with ProcessPoolExecutor(max_workers=min(n, len(payload)),
                                 initializer=_init_worker) as pool:
            return list(pool.map(_score_job, payload))
    except (OSError, RuntimeError, ImportError):
        return [_score_job(p) for p in payload]


def run_trials(fn, items: list, workers: int | None = None) -> list:
    """Map a picklable callable over independent trial descriptors, in order."""
    n = workers if workers is not None else worker_count()
    if n <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    try:
        with ProcessPoolExecutor(max_workers=min(n, len(items)),
                                 initializer=_init_worker) as pool:
            return list(pool.map(fn, items))
    except (OSError, RuntimeError, ImportError):
        return [fn(i) for i in items]
