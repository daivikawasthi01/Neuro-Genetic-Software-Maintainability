"""
stats.py — Statistical significance test: GA-selected vs All-Features ANN.

Fix applied vs previous version:
  - use_kfold=True in both GA and All-Features evaluation so results are
    consistent with baseline.py. The original used single-split which gave
    MSE values of 1.0-1.8 on bad random seeds, corrupting the paired test.
  - The absolute divergence cap has been removed. It clamped every trial to
    min(mse, 2.0), which was calibrated to bug-fix counts of 0-10. Two things
    were wrong with it: the MSE it caps is reported on the raw target scale,
    not the log1p scale the comment claimed, and once the target counts all
    commits (0-130) legitimate errors far exceed 2.0, so every trial saturated
    at exactly 2.0. The paired differences were then all zero and the test
    reported p = 1.0 with d = 0.0 regardless of the data. Divergence is still
    handled, but where it belongs and at the right scale: _train_fold caps each
    fold at max(4 x naive_mse, 2.0), so a value above that cannot reach here.
  - epochs explicitly set to 100 to match GA fitness evaluation settings.
"""

import json
import os
import numpy as np
from scipy.stats import wilcoxon
from src.reproducibility import (
    DEFAULT_BASE_SEED,
    append_run_log,
    make_metadata,
    seed_everything,
    trial_seed,
    write_json,
)


def run_significance_tests(
    csv_file: str,
    ga_chromosome: tuple,
    n_trials: int       = 20,
    base_seed: int      = DEFAULT_BASE_SEED,
    log_transform: bool = True,
    output_path: str    = 'data/results/stats_results.json',
) -> dict:
    """
    Run n_trials paired evaluations of GA-selected vs All-Features ANN.

    Both models use identical settings:
      - use_kfold=True   (5-fold stratified CV, matches baseline.py)
      - epochs=100       (matches GA fitness evaluation)
      - Different random seed per trial for the k-fold shuffle

    Wilcoxon Signed-Rank Test on the paired MSE differences.
    Cohen's d effect size.
    """
    from src.ann_model import train_and_evaluate_ann

    print(f"\n[STATS] Running {n_trials} paired trials (GA vs All Features)")
    print(f"  GA chromosome: {sum(ga_chromosome)}/{len(ga_chromosome)} features")
    print(f"  Settings: use_kfold=True, epochs=100, "
          f"divergence handled per fold at 4x naive MSE\n")

    seed_everything(base_seed)
    ga_mses,  ga_maes,  ga_r2s  = [], [], []
    all_mses, all_maes, all_r2s = [], [], []

    from src.parallel import evaluate_jobs
    seeds = [trial_seed(base_seed, t) for t in range(n_trials)]
    # Both conditions share each trial's seed, so the pairing is preserved.
    jobs = [(list(ga_chromosome), sd) for sd in seeds] + [(None, sd) for sd in seeds]
    # return_metrics gives MAE and R2 alongside MSE. R2 is the scale-free one,
    # and without it a reader cannot tell whether an MSE is good without first
    # knowing the repository's target variance.
    scored = evaluate_jobs(csv_file, jobs, epochs=100,
                           log_transform=log_transform, return_metrics=True)
    ga_scores, all_scores = scored[:n_trials], scored[n_trials:]

    for trial in range(1, n_trials + 1):
        ga, al = ga_scores[trial - 1], all_scores[trial - 1]

        ga_mses.append(ga['mse']);  ga_maes.append(ga['mae']);  ga_r2s.append(ga['r2'])
        all_mses.append(al['mse']); all_maes.append(al['mae']); all_r2s.append(al['r2'])

        print(f"  Trial {trial:02d}/{n_trials} — "
              f"GA: {ga['mse']:.4f} (R2 {ga['r2']:+.3f})  "
              f"All: {al['mse']:.4f} (R2 {al['r2']:+.3f})")

    ga_arr  = np.array(ga_mses)
    all_arr = np.array(all_mses)

    ga_mean  = float(ga_arr.mean())
    ga_std   = float(ga_arr.std())
    all_mean = float(all_arr.mean())
    all_std  = float(all_arr.std())

    improvement_pct = (all_mean - ga_mean) / (all_mean + 1e-9) * 100

    # Wilcoxon Signed-Rank Test (non-parametric, paired)
    # H0: no difference between GA and All-Features MSE distributions
    differences = all_arr - ga_arr
    if np.all(differences == 0):
        stat, p_value = 0.0, 1.0
    else:
        # 'pratt' rather than 'wilcox'. The 'wilcox' default discards tied
        # pairs outright, which shrinks n and makes the test anti-conservative
        # exactly when the two arms agree most -- the case this test is
        # supposed to be able to report as a tie. Pratt keeps the zeros in the
        # ranking and drops only their signed contribution.
        stat, p_value = wilcoxon(
            differences,
            alternative='two-sided',
            zero_method='pratt',
            method='auto',
        )

    # Cohen's d effect size on paired differences
    diff_mean = float(differences.mean())
    diff_std  = float(differences.std())
    cohens_d  = diff_mean / (diff_std + 1e-9) if diff_std > 0 else 0.0

    if abs(cohens_d) < 0.2:
        effect_label = "negligible"
    elif abs(cohens_d) < 0.5:
        effect_label = "small"
    elif abs(cohens_d) < 0.8:
        effect_label = "medium"
    else:
        effect_label = "large"

    significant = bool(p_value < 0.05)

    # Pretty print
    width = 52
    print(f"\n  {'─' * width}")
    print(f"  STATISTICAL SIGNIFICANCE TEST RESULTS")
    print(f"  {'─' * width}")
    print(f"  GA Mean MSE       : {ga_mean:.4f} ± {ga_std:.4f}")
    print(f"  All-Feat Mean MSE : {all_mean:.4f} ± {all_std:.4f}")
    print(f"  GA Mean R²        : {float(np.mean(ga_r2s)):+.4f}")
    print(f"  All-Feat Mean R²  : {float(np.mean(all_r2s)):+.4f}")
    print(f"  Improvement       : {improvement_pct:+.1f}%")
    print(f"  Wilcoxon p-value  : {p_value:.4f}")
    print(f"  Cohen's d         : {cohens_d:.3f} ({effect_label})")
    print(f"  Significant?      : {'YES ✓' if significant else 'NO  ✗'}")
    print(f"  {'─' * width}\n")

    results = {
        'ga_mean_mse':       ga_mean,
        'ga_std_mse':        ga_std,
        'all_features_mean_mse': all_mean,
        'all_features_std_mse':  all_std,
        'improvement_pct':   improvement_pct,
        'wilcoxon_statistic': float(stat),
        'wilcoxon_p_value':  float(p_value),
        'cohens_d':          cohens_d,
        'effect_size':       effect_label,
        'significant':       significant,
        'pct_improvement':   improvement_pct,
        'n_trials':          n_trials,
        'base_seed':         base_seed,
        'trial_seeds':       [trial_seed(base_seed, i) for i in range(n_trials)],
        'test': {
            'name': 'Wilcoxon signed-rank',
            'paired': True,
            'alternative': 'two-sided',
            'zero_method': 'pratt',
        },
        'ga_mses':           [float(v) for v in ga_mses],
        'all_mses':          [float(v) for v in all_mses],
        'ga_maes':           [float(v) for v in ga_maes],
        'all_maes':          [float(v) for v in all_maes],
        'ga_r2s':            [float(v) for v in ga_r2s],
        'all_r2s':           [float(v) for v in all_r2s],
        'ga_mae_mean':       float(np.mean(ga_maes)),
        'all_features_mae_mean': float(np.mean(all_maes)),
        'ga_r2_mean':        float(np.mean(ga_r2s)),
        'all_features_r2_mean':  float(np.mean(all_r2s)),
        'metadata': make_metadata({
            'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed,
            'ga_chromosome': list(ga_chromosome), 'protocol': '5-fold stratified CV',
        }),
    }

    write_json(output_path, results)
    append_run_log(
        'Task 1.2', 'src.stats.run_significance_tests',
        {'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed},
        output_path, 'Paired two-sided Wilcoxon and paired Cohen effect size recorded.',
    )
    print(f"  Saved to: {output_path}")
    return results


if __name__ == '__main__':
    # Quick test — needs ga_results.json to exist
    import json as _json
    with open('data/results/ga_results.json') as f:
        ga = _json.load(f)
    run_significance_tests(
        csv_file       = 'data/combined_dataset_clean.csv',
        ga_chromosome  = tuple(ga['chromosome']),
        n_trials       = 30,
    )
