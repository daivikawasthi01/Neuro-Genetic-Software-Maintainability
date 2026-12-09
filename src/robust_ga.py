"""A GA whose winner is chosen on comparable, repeated, held-back scores.

What was wrong with the original search
---------------------------------------
`FeatureSelectionGA.evolve` scores every chromosome in a generation on one
5-fold partition (`split_seed = base_seed + gen`) and keeps the highest fitness
ever seen. Two problems follow, both measured on the source-only corpus:

1. The final argmax compares scores taken on *different* partitions across
   generations, so the winner is partly whichever generation drew an easy
   split. Taking a maximum over a noisy objective selects for the noise.
2. Each chromosome is scored once. With 90-480 training rows a single 5-fold
   estimate moves a great deal with the partition, so the ranking the search
   acts on is itself noisy.

Together they produce the optimism the nested run exposed: inner R2 0.673
against 0.573 out of sample.

What this does instead
----------------------
- Every chromosome is scored on the same fixed set of `search_seeds`
  partitions, averaged. Scores are comparable across generations, and the
  average of several partitions is a steadier estimate than any one -- the
  repeated-CV fitness recommended for GA wrappers on scarce data.
- The winner is not the search argmax. The best `playoff_top` chromosomes by
  search fitness are re-scored on `playoff_seeds`, partitions the search never
  used, and the playoff decides. A chromosome that rode a lucky draw during the
  search has to repeat it on fresh splits to win.
- One fitness function, defined once. The original repeats the formula at two
  sites, and changing one without the other would make cached and uncached
  chromosomes score differently.

The fitness formula itself is unchanged (alpha * reference_mse / mse +
beta * (1 - n_selected / n_features)), so any difference against the original
GA comes from how the search is scored and decided, not from what it rewards.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.genetic_algorithm import FeatureSelectionGA
from src.parallel import _init_worker, _score_one, worker_count
from src.reproducibility import make_metadata, seed_everything


class RobustGA(FeatureSelectionGA):

    def __init__(self, *args, search_seeds: int = 2, playoff_seeds: int = 3,
                 playoff_top: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_seeds = [self.base_seed + 1000 * (r + 1)
                             for r in range(max(1, search_seeds))]
        self.playoff_seeds = [self.base_seed + 50_000 + 1000 * r
                              for r in range(max(1, playoff_seeds))]
        self.playoff_top = max(1, playoff_top)

    # -- fitness, defined once -------------------------------------------------
    def fitness_of(self, mse: float, n_selected: int) -> float:
        return (self.alpha * (self.reference_mse / (mse + 1e-6))
                + self.beta * (1.0 - n_selected / self.num_features))

    def _score(self, chromosomes: list, seeds: list) -> dict:
        """{chromosome: (fitness, mean_mse)} over `seeds`, scoring only misses."""
        jobs = [(c, s) for c in dict.fromkeys(chromosomes) for s in seeds
                if (c, s) not in self.evaluation_cache]
        if jobs:
            payload = [(self.csv_file, list(c), self.n_epochs, 32,
                        self.use_kfold, s, self.log_transform) for c, s in jobs]
            n = worker_count()
            mses = None
            if n > 1 and len(payload) > 1:
                try:
                    with ProcessPoolExecutor(max_workers=min(n, len(payload)),
                                             initializer=_init_worker) as pool:
                        mses = list(pool.map(_score_one, payload))
                except (OSError, RuntimeError, ImportError):
                    mses = None
            if mses is None:
                mses = [_score_one(p) for p in payload]
            for (c, s), m in zip(jobs, mses):
                self.evaluation_cache[(c, s)] = (self.fitness_of(m, sum(c)), float(m))
        out = {}
        for c in dict.fromkeys(chromosomes):
            m = float(np.mean([self.evaluation_cache[(c, s)][1] for s in seeds]))
            out[c] = (self.fitness_of(m, sum(c)), m)
        return out

    # -- search ------------------------------------------------------------------
    def evolve(self) -> dict:
        print("=" * 60)
        print(" ROBUST GA  features %d | pop %d | gens %d | search seeds %d | "
              "playoff %d x %d seeds"
              % (self.num_features, self.population_size, self.generations,
                 len(self.search_seeds), self.playoff_top, len(self.playoff_seeds)))
        print("=" * 60)

        seed_everything(self.base_seed)
        self.history = []
        population = [self.generate_random_chromosome()
                      for _ in range(self.population_size)]
        best_fitness, stagnation = -float("inf"), 0

        for gen in range(self.generations):
            scores = self._score(population, self.search_seeds)
            scored = [(c, scores[c][0], scores[c][1]) for c in population]
            gen_best = max(scored, key=lambda t: t[1])
            if gen_best[1] > best_fitness + 1e-12:
                best_fitness, stagnation = gen_best[1], 0
            else:
                stagnation += 1
            self.history.append({
                "generation": gen + 1,
                "best_mse": float(gen_best[2]),
                "best_fitness": float(gen_best[1]),
                "n_features": int(sum(gen_best[0])),
                "mutation_rate": float(self._current_mutation_rate(gen)),
            })
            print("  gen %2d  best fit %.4f  mse %.4f  feats %2d  stagnation %d"
                  % (gen + 1, gen_best[1], gen_best[2], sum(gen_best[0]), stagnation))
            if stagnation >= self.stagnation_limit:
                break

            scored.sort(key=lambda t: t[1], reverse=True)
            nxt = [t[0] for t in scored[:2]]
            while len(nxt) < self.population_size:
                c1, c2 = self.crossover(self.tournament_selection(scored),
                                        self.tournament_selection(scored))
                nxt.append(self._ensure_valid(self.mutate(c1, gen)))
                if len(nxt) < self.population_size:
                    nxt.append(self._ensure_valid(self.mutate(c2, gen)))
            population = nxt

        # Every chromosome scored on all search seeds is a playoff candidate.
        searched = [c for c in {k[0] for k in self.evaluation_cache}
                    if all((c, s) in self.evaluation_cache for s in self.search_seeds)]
        search_scores = self._score(searched, self.search_seeds)
        top = sorted(searched, key=lambda c: search_scores[c][0],
                     reverse=True)[: self.playoff_top]
        playoff = self._score(top, self.playoff_seeds)
        winner = max(top, key=lambda c: playoff[c][0])

        names = [self.feature_names[i] for i, v in enumerate(winner) if v == 1]
        print("  playoff: %d candidates -> %d features, playoff mse %.4f "
              "(search mse %.4f)" % (len(top), sum(winner), playoff[winner][1],
                                     search_scores[winner][1]))
        return {
            "chromosome": list(winner),
            "feature_names": names,
            "best_mse": float(playoff[winner][1]),
            "best_fitness": float(playoff[winner][0]),
            "search_mse": float(search_scores[winner][1]),
            "search_argmax_changed": bool(
                winner != max(searched, key=lambda c: search_scores[c][0])),
            "n_selected": int(sum(winner)),
            "n_total": self.num_features,
            "history": self.history,
            "cache_size": len(self.evaluation_cache),
            "complete": True,
            "base_seed": self.base_seed,
            "metadata": make_metadata({
                "dataset": self.csv_file, "population_size": self.population_size,
                "generations": self.generations, "alpha": self.alpha,
                "beta": self.beta, "base_seed": self.base_seed,
                "search_seeds": self.search_seeds,
                "playoff_seeds": self.playoff_seeds,
                "playoff_top": self.playoff_top,
            }),
        }
