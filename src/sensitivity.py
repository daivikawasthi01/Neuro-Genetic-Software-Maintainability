"""Alpha/beta sensitivity: how the GA's weighting changes what it selects.

The fitness balances accuracy against parsimony:

    fitness = alpha * (reference_mse / mse) + beta * (1 - k / n)

alpha and beta decide how much a feature has to earn its place. This module
re-runs the GA for each (alpha, beta) pair and reports the chromosome it
converges on and how that chromosome then scores.

Why it was rewritten
--------------------
The previous implementation did not run the GA. It re-scored cached chromosome
evaluations with random.choices, so the reported MSE for a cell was whichever
cached evaluation happened to win a draw -- which is why the published grid had
only three distinct MSE values across sixteen cells. It also used
`alpha * (1.0 / mse)` while the GA itself uses `alpha * (reference_mse / mse)`,
so the fitness column was on a different scale from the GA's own. It read a
cache path nothing ever wrote, fell through to a branch that fabricated
evaluations as `mse * (1 + 0.05 * delta_n)`, and wrote no artifact at all.

This version runs the real GA per cell with the real fitness function, and
fails rather than inventing numbers. It is correspondingly slower: cost is
one full GA run per cell, so a 3x3 grid is nine GA runs.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from src.ann_model import feature_columns
from src.parallel import evaluate_jobs
from src.reproducibility import (
    DEFAULT_BASE_SEED,
    DEFAULT_N_TRIALS,
    append_run_log,
    make_metadata,
    seed_everything,
    trial_seed,
    write_json,
)


def _score_mask(csv_file, mask, n_trials, base_seed, log_transform):
    """Score a chromosome on the same protocol as every other arm."""
    seeds = [trial_seed(base_seed, i) for i in range(n_trials)]
    out = evaluate_jobs(csv_file, [(mask, s) for s in seeds],
                        log_transform=log_transform, return_metrics=True)
    return (float(np.mean([o["mse"] for o in out])),
            float(np.mean([o["r2"] for o in out])))


def run_sensitivity(
    csv_file: str,
    alphas: list = None,
    betas: list = None,
    *,
    generations: int = 10,
    pop_size: int = 15,
    n_trials: int = 5,
    base_seed: int = DEFAULT_BASE_SEED,
    log_transform: bool = True,
    output_path: str = "data/results/sensitivity_results.json",
) -> dict:
    """Run the GA once per (alpha, beta) cell and record what it selects.

    n_trials defaults lower than the main comparison: the grid multiplies
    everything by the number of cells, and the question here is how selection
    shifts with the weighting, not a precise error for each cell.
    """
    from src.genetic_algorithm import FeatureSelectionGA

    alphas = alphas or [0.5, 1.0, 2.0]
    betas  = betas  or [0.1, 0.5, 1.0]

    df   = pd.read_csv(csv_file)
    cols = feature_columns(df)
    stem = os.path.splitext(os.path.basename(csv_file))[0]
    cells = [(a, b) for a in alphas for b in betas]

    print(f"\n[SENSITIVITY] {len(cells)} cells, one full GA run each")
    print(f"  Dataset: {csv_file}  ({len(cols)} features)")
    print(f"  alphas={alphas}  betas={betas}  pop={pop_size} gens={generations}\n")

    t_start = time.time()
    grid = []
    for i, (alpha, beta) in enumerate(cells, 1):
        seed_everything(base_seed)
        tmp = os.path.join("data/results", stem, "sens_tmp")
        os.makedirs(tmp, exist_ok=True)
        ck = os.path.join(tmp, f"ck_a{alpha}_b{beta}.json")
        rp = os.path.join(tmp, f"res_a{alpha}_b{beta}.json")
        ga = FeatureSelectionGA(
            csv_file=csv_file, population_size=pop_size, generations=generations,
            alpha=alpha, beta=beta, base_seed=base_seed,
            checkpoint_path=ck, results_path=rp,
        )
        res = ga.evolve()
        mask = list(res["chromosome"])
        mse, r2 = _score_mask(csv_file, mask, n_trials, base_seed, log_transform)
        names = [c for c, b_ in zip(cols, mask) if b_]
        grid.append({
            "alpha": alpha, "beta": beta,
            "n_selected": int(sum(mask)), "n_total": len(cols),
            "chromosome": [int(x) for x in mask],
            "selected_features": names,
            "ga_internal_best_mse": float(res.get("best_mse", float("nan"))),
            # Scored independently of the search that chose it: the GA's own
            # best MSE is optimistic because it is the maximum over everything
            # it tried.
            "held_out_mean_mse": mse,
            "held_out_mean_r2": r2,
        })
        print(f"  [{i:2d}/{len(cells)}] alpha={alpha:<4} beta={beta:<4} "
              f"-> {sum(mask):2d}/{len(cols)} feats  "
              f"MSE {mse:9.4f}  R2 {r2:+.3f}")
        # Per-cell scratch files: the grid's own artifact is what matters,
        # and leaving nine ga_results.json lookalikes around invites someone
        # to read one as the repository's real result.
        for scratch in (ck, rp):
            if os.path.exists(scratch):
                os.remove(scratch)

    # The headline of a sensitivity analysis is stability: if the selection is
    # the same everywhere the weighting does not matter, and if it is different
    # everywhere the result is a knob rather than a finding.
    uniq = {tuple(c["chromosome"]) for c in grid}
    counts = [c["n_selected"] for c in grid]
    from collections import Counter
    freq = Counter(f for c in grid for f in c["selected_features"])
    stable = sorted([f for f, n in freq.items() if n == len(grid)])

    payload = {
        "grid": grid,
        "alphas": alphas, "betas": betas,
        "distinct_chromosomes": len(uniq),
        "n_cells": len(grid),
        "n_selected_min": int(min(counts)), "n_selected_max": int(max(counts)),
        "features_selected_in_every_cell": stable,
        "feature_selection_frequency": dict(freq.most_common()),
        "config": {"generations": generations, "pop_size": pop_size,
                   "n_trials": n_trials, "base_seed": base_seed},
        "metadata": make_metadata({
            "dataset": csv_file, "cells": len(grid), "base_seed": base_seed,
            "protocol": "one full GA run per cell, scored on 5-fold CV",
        }),
    }
    write_json(output_path, payload)
    append_run_log(
        "Sensitivity", "src.sensitivity.run_sensitivity",
        {"dataset": csv_file, "cells": len(grid), "base_seed": base_seed},
        output_path, "Alpha/beta grid, one GA run per cell.",
    )
    print(f"\n  distinct chromosomes: {len(uniq)}/{len(grid)}   "
          f"features kept: {min(counts)}-{max(counts)}")
    print(f"  selected in every cell: {stable or 'none'}")
    print(f"  elapsed {(time.time() - t_start)/60:.1f} min -> {output_path}")
    return payload


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--alphas", default="0.5,1.0,2.0")
    p.add_argument("--betas", default="0.1,0.5,1.0")
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--pop-size", type=int, default=15)
    p.add_argument("--n-trials", type=int, default=5)
    p.add_argument("--output", default=None)
    a = p.parse_args()
    stem = os.path.splitext(os.path.basename(a.dataset))[0]
    run_sensitivity(
        a.dataset,
        alphas=[float(x) for x in a.alphas.split(",")],
        betas=[float(x) for x in a.betas.split(",")],
        generations=a.generations, pop_size=a.pop_size, n_trials=a.n_trials,
        output_path=a.output or f"data/results/{stem}/sensitivity_results.json",
    )
