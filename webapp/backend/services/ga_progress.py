"""The thesis' RobustGA with a live progress callback.

RobustGA appends one record per generation to self.history and scores every
population through self._score. Neither is touched here: `history` becomes a
property whose list fires a callback on append, and `_score` remembers the
latest search population's scores so the callback can report the generation's
best subset by name and the population's diversity. The search itself, its
seeds and its result are exactly the thesis'.
"""
from __future__ import annotations

import itertools

import numpy as np

from src.robust_ga import RobustGA


class _NotifyingList(list):
    def __init__(self, items, on_append):
        super().__init__(items)
        self._on_append = on_append

    def append(self, item):
        super().append(item)
        try:
            self._on_append(item)
        except Exception:          # progress reporting must never break the search
            pass


def diversity(population) -> float:
    """Mean pairwise Hamming distance between chromosomes, as a share of their length."""
    pop = [tuple(c) for c in population]
    if len(pop) < 2:
        return 0.0
    L = len(pop[0]) or 1
    d = [sum(a != b for a, b in zip(x, y)) / L for x, y in itertools.combinations(pop, 2)]
    return float(np.mean(d))


class ProgressGA(RobustGA):
    def __init__(self, *args, on_generation=None, on_phase=None, **kwargs):
        self._history = []
        self._on_generation = on_generation
        self._on_phase = on_phase
        self._last_population: list = []
        self._last_scores: dict = {}
        self._n_scored_calls = 0
        super().__init__(*args, **kwargs)

    # history: a list whose append reports the generation
    @property
    def history(self):
        return self._history

    @history.setter
    def history(self, value):
        self._history = _NotifyingList(value or [], self._report)

    def _score(self, chromosomes, seeds):
        out = super()._score(chromosomes, seeds)
        if list(seeds) == list(self.search_seeds):
            self._last_population = list(chromosomes)
            self._last_scores = out
        elif list(seeds) == list(self.playoff_seeds) and self._on_phase:
            try:
                self._on_phase("playoff", len(set(map(tuple, chromosomes))))
            except Exception:
                pass
        return out

    def _report(self, rec: dict):
        if not self._on_generation:
            return
        best = None
        if self._last_scores:
            best = max(self._last_population, key=lambda c: self._last_scores[c][0])
        names = [self.feature_names[i] for i, b in enumerate(best or []) if b]
        mse = float(rec.get("best_mse", float("nan")))
        self._on_generation({
            "generation": int(rec.get("generation", 0)),
            "generations": int(self.generations),
            "best_fitness": float(rec.get("best_fitness", float("nan"))),
            "best_mse": mse,
            "cv_r2": float(1.0 - mse / self.reference_mse) if self.reference_mse else None,
            "n_features": int(rec.get("n_features", len(names))),
            "best_features": names,
            "diversity": diversity(self._last_population),
            "evaluations": len(self.evaluation_cache),
        })
