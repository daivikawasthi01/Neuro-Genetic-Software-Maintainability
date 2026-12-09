"""Consensus feature selection from the genetic algorithm's own search.

The problem this addresses, measured. On the source-only corpus the GA's
internal fitness reports its chosen subset at roughly four times lower MSE than
the all-features reference, while nested cross-validation puts the same subset
slightly *behind* all features out of sample (R2 0.5730 against 0.5840). At the
same time the subset chosen varies sharply between outer folds: mean pairwise
Jaccard 0.325, with three repositories of eleven having no feature selected in
every fold. An inner score that good alongside an outer score that poor, with
an unstable choice, is the signature of selection overfitting rather than of a
weak model.

Where it enters is specific. `calculate_fitness` already varies the split seed
per generation, so no single chromosome can be tuned to one fixed set of folds.
But the chromosome finally returned is the single highest-fitness one ever
seen, and it was scored on one generation's seed. Taking a maximum over a noisy
objective selects partly for noise: the winner is the chromosome that was both
good and lucky.

The remedy is to stop taking the argmax and read the whole search instead. The
GA's evaluation cache already holds every chromosome it scored, with the seed
it was scored under -- typically a hundred or more per run, at no extra cost,
since they have all been paid for. Features that genuinely help appear in good
chromosomes repeatedly and across seeds; features that were along for a lucky
ride do not. Keeping those above a selection-frequency threshold is stability
selection in the sense of Meinshausen and Buhlmann (JRSS-B 2010), applied to
the trajectory the GA has already traced.

Scores are ranked within each seed before pooling. MSE is not comparable across
seeds -- a seed whose folds happen to isolate the heavy-tailed files reports
larger errors for every chromosome -- so pooling raw values would weight whole
seeds rather than chromosomes. Ranking within seed removes that.
"""

from __future__ import annotations

import numpy as np

# Fraction of each seed's evaluated chromosomes treated as "good". A third is
# wide enough that the frequency estimate rests on many chromosomes rather than
# a handful, and narrow enough to exclude the clearly poor ones.
TOP_FRACTION = 0.34

# How many standard errors above the background inclusion rate a feature must
# sit to be kept. An absolute cut cannot work here: the GA's chromosomes are
# drawn around a roughly even inclusion rate, so a feature that does nothing
# still appears in about half of them, and a fixed 0.5 threshold keeps noise.
# The background rate is therefore measured from the search itself and the
# threshold set at Z binomial standard errors above it, which adapts to both
# the inclusion rate and how many chromosomes were scored.
#
# Z = 1.5 rather than the textbook 2.0, chosen by simulation against the cache
# sizes this GA actually produces. With a population of 12 over 8 generations
# the cache holds under a hundred chromosomes, so the frequency estimate is
# noisy and a 2-sigma bar is too strict: planting five useful features among
# twenty-five, z = 2.0 recovers 3.5 of them and z = 1.5 recovers 4.5, at a cost
# of 0.6 false positives against 0.1. Missing half the real signal is the worse
# error here, since a false positive only adds a feature the model can ignore.
Z = 1.5

# Retained for callers that want a plain frequency cut.
THRESHOLD = 0.5


def selection_frequency(cache: dict, n_features: int,
                        top_fraction: float = TOP_FRACTION) -> tuple:
    """How often each feature appears among the better chromosomes scored.

    `cache` is the GA's `evaluation_cache`: {(chromosome, seed): (fitness, mse)}.

    Returns (frequency, background, n_top): the inclusion rate among the good
    chromosomes, the rate among every chromosome scored -- which is the rate a
    useless feature reaches by construction -- and how many chromosomes the
    first was computed over, which sets its standard error.
    """
    by_seed: dict = {}
    for key, value in cache.items():
        chromosome, seed = key
        # (fitness, mse); rank on MSE, which is the accuracy term alone. Using
        # fitness would re-import the parsimony bonus into a frequency count
        # that is meant to measure usefulness, not size.
        mse = value[1] if isinstance(value, (tuple, list)) else float(value)
        if not np.isfinite(mse):
            continue
        by_seed.setdefault(seed, []).append((float(mse), tuple(chromosome)))

    counts = np.zeros(n_features, dtype=float)
    background = np.zeros(n_features, dtype=float)
    total, seen = 0, 0
    for _, entries in by_seed.items():
        entries.sort(key=lambda t: t[0])
        k = max(1, int(round(top_fraction * len(entries))))
        for _, chromosome in entries[:k]:
            counts += np.asarray(chromosome, dtype=float)
            total += 1
        # Every chromosome scored under this seed, good or not: the rate a
        # feature appears at by construction rather than by merit.
        for _, chromosome in entries:
            background += np.asarray(chromosome, dtype=float)
            seen += 1
    if total == 0:
        z = np.zeros(n_features, dtype=float)
        return z, z.copy(), 0
    return counts / total, background / max(seen, 1), total


def consensus_chromosome(cache: dict, n_features: int,
                         top_fraction: float = TOP_FRACTION,
                         z: float = Z,
                         fallback: list | None = None) -> tuple:
    """The consensus subset, and the frequencies it was derived from.

    A feature is kept when its inclusion rate among the good chromosomes sits
    at least `z` binomial standard errors above the rate it reaches among all
    chromosomes scored. That background rate is near 0.5 by construction, so
    an absolute cut would keep half the noise features; measuring it from the
    search makes the threshold adapt to the inclusion rate and to how many
    chromosomes were evaluated.

    Returns (chromosome, frequencies). If no feature clears the bar the
    highest-frequency features are taken instead, so the caller always receives
    a usable subset: an empty mask is not a selection, it is a failure, and it
    would silently become an error much later.
    """
    freq, background, n_top = selection_frequency(cache, n_features, top_fraction)
    if n_top > 0:
        se = np.sqrt(np.clip(background * (1.0 - background), 1e-9, None) / n_top)
        chromosome = [int(f >= b + z * s)
                      for f, b, s in zip(freq, background, se)]
    else:
        chromosome = [0] * n_features

    if sum(chromosome) == 0:
        if fallback is not None and sum(fallback) > 0:
            return tuple(int(b) for b in fallback), freq
        # Take the features the search liked most, however faintly.
        k = max(1, int(round(0.25 * n_features)))
        order = np.argsort(-freq)[:k]
        chromosome = [0] * n_features
        for i in order:
            chromosome[int(i)] = 1
    return tuple(chromosome), freq


def describe(freq: np.ndarray, names: list, chromosome=None,
             limit: int = 8) -> str:
    """One readable line: the most consistently chosen features."""
    order = np.argsort(-np.asarray(freq, float))
    parts = ["%s %.2f" % (names[i], freq[i]) for i in order[:limit]
             if freq[i] > 0]
    kept = int(sum(chromosome)) if chromosome is not None else -1
    return "  consensus kept %d | top: %s" % (kept, ", ".join(parts))
