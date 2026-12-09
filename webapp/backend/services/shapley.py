"""Shapley values of the ANN ensemble's prediction, on the selected features.

The value of a coalition S for file x is the ensemble's prediction for a row
that takes x's value on the features in S and the training median on the rest:

    v(S) = f(x_S, median_{~S})

    phi_j = sum over S not containing j of |S|! (k-|S|-1)! / k! * (v(S + j) - v(S))

With k selected features every coalition is one prediction row, so a file
costs 2^k rows. The rows of every file are built up front and predicted in the
same forward pass as the "today" rows, so every number on a results page comes
from the same trained ensemble.

When N * 2^k exceeds the row budget, Shapley values are estimated by sampling
permutations within the same budget (Strumbelj and Kononenko 2014). Each
permutation's marginal contributions still telescope exactly to
f(x) - f(baseline), so the bars of a waterfall always add up to the prediction.
"""
from __future__ import annotations

from math import factorial

import numpy as np


class ShapPlan:
    """Coalition rows for N files and the bookkeeping to turn their predictions into
    Shapley values.

    Row layout of `rows()` (to be appended after the N "today" rows):
      [0]                    the baseline row (no feature present), shared
      [1 : 1 + N*m]          m coalition rows per file
    The full coalition of file i is the today row i itself.
    """

    def __init__(self, X: np.ndarray, baseline: np.ndarray, budget: int, seed: int = 42):
        self.X = np.asarray(X, dtype=np.float64)
        self.base = np.asarray(baseline, dtype=np.float64)
        self.n, self.k = self.X.shape
        full = 1 << self.k
        if self.n * full <= budget or self.k <= 1:
            self.method = "exact"
            # every proper, non-empty coalition, as bitmasks
            self.masks = np.arange(1, full - 1, dtype=np.int64)
            self.n_perm = 0
        else:
            self.method = "sampled"
            per_perm = max(1, self.k - 1)       # prefixes 1..k-1; empty and full are shared
            self.n_perm = int(max(2, (budget - self.n - 1) // max(1, self.n * per_perm)))
            self.n_perm -= self.n_perm % 2       # antithetic pairs
            self.n_perm = max(2, self.n_perm)
            rng = np.random.default_rng(seed)
            perms = []
            for _ in range(self.n_perm // 2):
                p = rng.permutation(self.k)
                perms += [p, p[::-1]]
            self.perms = np.array(perms)                     # (P, k)
            # prefix masks: after t features of the permutation (t = 1 .. k-1)
            masks = []
            for p in self.perms:
                m = 0
                for t in range(self.k - 1):
                    m |= 1 << int(p[t])
                    masks.append(m)
            self.masks = np.array(masks, dtype=np.int64)     # per file, P*(k-1) rows
        self.m = len(self.masks)

    @property
    def n_rows(self) -> int:
        return 1 + self.n * self.m

    def rows(self) -> np.ndarray:
        bits = ((self.masks[:, None] >> np.arange(self.k)[None, :]) & 1).astype(bool)  # (m, k)
        out = np.empty((self.n_rows, self.k), dtype=np.float32)
        out[0] = self.base
        if self.m:
            block = np.where(bits[None, :, :], self.X[:, None, :], self.base[None, None, :])
            out[1:] = block.reshape(self.n * self.m, self.k)
        return out

    def values(self, today_pred: np.ndarray, coalition_pred: np.ndarray) -> tuple[np.ndarray, float]:
        """(phi of shape (N, k), baseline prediction)."""
        today_pred = np.asarray(today_pred, dtype=np.float64)
        coalition_pred = np.asarray(coalition_pred, dtype=np.float64)
        f0 = float(coalition_pred[0])
        k, n = self.k, self.n
        full_mask = (1 << k) - 1
        per_file = coalition_pred[1:].reshape(n, self.m) if self.m else np.zeros((n, 0))

        if self.method == "exact":
            # v[i, mask] for every mask 0 .. 2^k - 1
            v = np.empty((n, 1 << k), dtype=np.float64)
            v[:, 0] = f0
            v[:, full_mask] = today_pred
            if self.m:
                v[:, self.masks] = per_file
            phi = np.zeros((n, k))
            sizes = np.array([bin(s).count("1") for s in range(1 << k)])
            weight = np.array([factorial(s) * factorial(k - s - 1) / factorial(k)
                               if s < k else 0.0 for s in range(k + 1)])
            for j in range(k):
                bit = 1 << j
                without = np.array([s for s in range(1 << k) if not s & bit], dtype=np.int64)
                w = weight[sizes[without]]
                phi[:, j] = ((v[:, without | bit] - v[:, without]) * w[None, :]).sum(axis=1)
            return phi, f0

        # sampled: walk each permutation's prefixes
        phi = np.zeros((n, k))
        per_perm = k - 1
        for pi, p in enumerate(self.perms):
            prev = np.full(n, f0)
            for t in range(k):
                if t < k - 1:
                    cur = per_file[:, pi * per_perm + t]
                else:
                    cur = today_pred
                phi[:, int(p[t])] += cur - prev
                prev = cur
        phi /= len(self.perms)
        return phi, f0


def exact_shapley_bruteforce(f, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Reference implementation for tests: phi_j by enumerating coalitions of one row."""
    k = len(x)
    phi = np.zeros(k)
    for j in range(k):
        for s in range(1 << k):
            if s & (1 << j):
                continue
            size = bin(s).count("1")
            w = factorial(size) * factorial(k - size - 1) / factorial(k)
            with_j = np.where([(s | (1 << j)) >> t & 1 for t in range(k)], x, base)
            without = np.where([s >> t & 1 for t in range(k)], x, base)
            phi[j] += w * (f(with_j) - f(without))
    return phi
