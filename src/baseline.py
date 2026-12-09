"""
baseline.py — Automated baseline comparison for research credibility.

Runs four parallel evaluations:
  ALL      — ANN trained on all features (mirrors base paper approach)
  RANDOM   — ANN trained on a random subset the same size as GA-selected
  GA       — ANN trained on GA-selected features
  XGB_GA   — XGBoost trained on GA-selected features (model comparison)

The XGBoost baseline answers a secondary research question:
  "Is the ANN the right model for this task, or would a tree-based model
   generalise better on this small tabular dataset?"
Including it strengthens the paper: either the ANN wins (justifying the
architecture) or XGBoost wins (which is a finding in itself).

Results saved to data/results/baseline_results.json.
"""

import json
import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold

from src.ann_model import (train_and_evaluate_ann, load_dataset, feature_columns,
                           stratify_bins)
from src.reproducibility import (
    DEFAULT_BASE_SEED,
    DEFAULT_N_FOLDS,
    append_run_log,
    make_metadata,
    seed_everything,
    trial_seed,
    write_json,
)


def _xgb_cv_mse(
    csv_file: str,
    feature_mask: list,
    n_folds: int        = 5,
    split_seed: int     = 42,
    log_transform: bool = True,
    params: dict | None = None,
    return_metrics: bool = False,
) -> float | dict:
    """
    5-fold stratified CV for XGBoost on the given feature mask.
    Returns MSE on the original target scale (back-transformed if log_transform),
    or {'mse', 'mae', 'r2', 'y_true', 'y_pred'} when return_metrics is set. The ANN arms already
    report all three; without this the XGBoost rows carry no scale-free metric,
    which is exactly what is needed to compare across repositories.
    """
    try:
        from xgboost import XGBRegressor
    except ImportError:
        # graceful skip if xgboost not installed
        nan = float('nan')
        return {'mse': nan, 'mae': nan, 'r2': nan} if return_metrics else nan

    df    = pd.read_csv(csv_file)
    from src.target import resolve as _resolve_target
    y_all = df[_resolve_target(df)].values.astype(float)
    feature_cols = feature_columns(df)
    X_all = df[feature_cols].values.astype(float)

    mask_idx = [i for i, v in enumerate(feature_mask) if v == 1]
    X_all    = X_all[:, mask_idx]
    y_model  = np.log1p(y_all) if log_transform else y_all.copy()

    y_bins = stratify_bins(y_all)
    skf    = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    mses   = []
    maes   = []
    r2s    = []
    # Pooled out-of-fold predictions. The folds partition the data, so
    # concatenating them covers every row exactly once, which is what the
    # ranking measures need; averaging a per-fold AUC would not be the same.
    oof_true, oof_pred = [], []

    for tr_idx, va_idx in skf.split(X_all, y_bins):
        scaler   = MinMaxScaler()
        X_tr     = scaler.fit_transform(X_all[tr_idx])
        X_va     = scaler.transform(X_all[va_idx])
        y_tr_m   = y_model[tr_idx]
        y_va_orig = y_all[va_idx]

        model_params = {
            'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 4,
            'subsample': 0.8, 'colsample_bytree': 0.8,
            'n_jobs': 1,  # Prevent OpenMP conflicts on macOS
            'random_state': split_seed, 'verbosity': 0,
            'early_stopping_rounds': 20,
            'eval_metric': 'rmse',
        }
        if params:
            model_params.update(params)
        model = XGBRegressor(**model_params)
        model.fit(X_tr, y_tr_m,
                  eval_set=[(X_va, y_va_orig if not log_transform else np.log1p(y_va_orig))],
                  verbose=False)

        preds = model.predict(X_va)
        if log_transform:
            # Duan's smearing (JASA 78:605-610, 1983), computed on the training
            # fold only. expm1 of a model fitted on log1p estimates the
            # conditional median, not the mean, so without this the XGBoost arm
            # is biased low -- and it is the arm the ANN has to beat, so
            # correcting only the ANN would be flattering it.
            resid = y_tr_m - model.predict(X_tr)
            smear = float(np.clip(np.mean(np.exp(resid)), 0.5, 2.0))
            preds = np.expm1(np.maximum(preds, 0)) * smear
        oof_true.append(y_va_orig)
        oof_pred.append(preds)
        mses.append(float(np.mean((preds - y_va_orig) ** 2)))
        if return_metrics:
            from sklearn.metrics import mean_absolute_error, r2_score
            maes.append(float(mean_absolute_error(y_va_orig, preds)))
            r2s.append(float(r2_score(y_va_orig, preds))
                       if len(y_va_orig) > 1 else 0.0)

    if return_metrics:
        return {'mse': float(np.mean(mses)),
                'mae': float(np.mean(maes)),
                'r2':  float(np.mean(r2s)),
                'y_true': np.concatenate(oof_true),
                'y_pred': np.concatenate(oof_pred)}
    return float(np.mean(mses))


def _tune_xgb(csv_file: str, feature_mask: list, n_trials: int, seed: int) -> dict:
    """Tune XGBoost once using the same stratified CV objective as evaluation."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 2, 8),
            'min_child_weight': trial.suggest_float('min_child_weight', 0.5, 10.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        }
        return _xgb_cv_mse(csv_file, feature_mask, split_seed=seed,
                           params=params)

    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {**study.best_params, 'best_cv_mse': float(study.best_value), 'n_trials': n_trials}


def _reference_predictors(csv_file: str, n_folds: int = 5,
                          split_seed: int = 42) -> dict:
    """Score two model-free references on the same folds the models use.

    mean        -- predict the training fold's mean for every file. Establishes
                   what an MSE of a given size is worth: a model that cannot
                   beat this has learned nothing.
    persistence -- predict that a file attracts as many commits after the
                   snapshot as it did before it. Maintenance burden is partly
                   inertia, so this is the reference a model genuinely has to
                   beat for the remaining features to be carrying information.
    """
    X_all, y_all, feature_cols, _ = load_dataset(csv_file)
    y_bins = stratify_bins(y_all)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)

    # Read straight from the file: recent_commit_frequency is deliberately kept
    # out of the feature space, so it does not appear in feature_cols. Fall back
    # to lifetime commits only for datasets mined before it existed, where the
    # window mismatch makes the comparison markedly weaker.
    frame = pd.read_csv(csv_file)
    if 'recent_commit_frequency' in frame.columns:
        past = frame['recent_commit_frequency'].values.astype(np.float64)
    elif 'commit_frequency' in frame.columns:
        past = frame['commit_frequency'].values.astype(np.float64)
    else:
        past = None

    mean_mses, persist_mses = [], []
    for tr_idx, va_idx in skf.split(X_all, y_bins):
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        mean_mses.append(float(np.mean((y_va - y_tr.mean()) ** 2)))
        if past is not None:
            # With a matched window the counts are already on the target's scale,
            # so the ratio is close to one and corrects only for drift in
            # overall activity between the two periods.
            scale = (y_tr.mean() / past[tr_idx].mean()) if past[tr_idx].mean() else 0.0
            persist_mses.append(float(np.mean((y_va - past[va_idx] * scale) ** 2)))

    out = {'mean_predictor': {'mses': mean_mses,
                              'mean': float(np.mean(mean_mses)),
                              'std': float(np.std(mean_mses))}}
    if persist_mses:
        out['persistence'] = {'mses': persist_mses,
                              'mean': float(np.mean(persist_mses)),
                              'std': float(np.std(persist_mses))}
    return out


def _build_mask(n_total: int, selected_indices: list) -> list:
    mask = [0] * n_total
    for i in selected_indices:
        mask[i] = 1
    return mask


def run_baselines(
    csv_file: str,
    ga_chromosome: tuple,
    n_trials: int       = 20,
    base_seed: int      = DEFAULT_BASE_SEED,
    xgb_tune_trials: int = 50,
    tune_xgb: bool      = True,
    log_transform: bool = True,
    output_path: str    = "data/results/baseline_results.json",
) -> dict:
    """
    Runs n_trials of each baseline and returns MSE distributions.

    Args:
        csv_file:      Path to cleaned dataset CSV.
        ga_chromosome: Best chromosome tuple from GA.evolve().
        n_trials:      Number of independent ANN runs per method (different seeds).
        log_transform: Must match what was used during GA training.
        output_path:   Where to save the JSON results.

    Returns:
        {
          'all_features':    {'mses': [...], 'mean': x, 'std': x},
          'random_subset':   {'mses': [...], 'mean': x, 'std': x},
          'ga_selected':     {'mses': [...], 'mean': x, 'std': x},
          'n_trials':        n_trials,
          'ga_n_features':   k,
          'total_features':  n,
        }
    """
    df          = pd.read_csv(csv_file)
    feat_cols   = feature_columns(df)
    n_total     = len(feat_cols)
    n_ga        = int(sum(ga_chromosome))
    all_mask    = [1] * n_total
    ga_mask     = list(ga_chromosome)


    seed_everything(base_seed)
    xgb_params = None
    xgb_model_params = None
    if tune_xgb:
        print(f"\n[BASELINES] Tuning XGBoost ({xgb_tune_trials} Optuna trials)")
        xgb_params = _tune_xgb(csv_file, ga_mask, xgb_tune_trials, base_seed)
        xgb_model_params = {
            key: value for key, value in xgb_params.items()
            if key not in {'best_cv_mse', 'n_trials'}
        }

    results = {
        'all_features':  {'mses': []},
        'random_subset': {'mses': []},
        'ga_selected':   {'mses': []},
        'xgb_ga':        {'mses': []},   # XGBoost on GA features
        'xgb_ga_tuned':  {'mses': []},
    }

    print(f"\n[BASELINES] Running {n_trials} trials × 4 methods "
          f"(GA uses {n_ga}/{n_total} features)")

    for trial in range(n_trials):
        seed = trial_seed(base_seed, trial)
        seed_everything(seed)

        mse_all = train_and_evaluate_ann(
            csv_file, feature_mask=all_mask,
            use_kfold=True, split_seed=seed, log_transform=log_transform,
            return_metrics=True,
        )
        results['all_features']['mses'].append(mse_all['mse'])
        _record_ranking(results['all_features'], mse_all)
        results['all_features'].setdefault('maes', []).append(mse_all['mae'])
        results['all_features'].setdefault('r2s', []).append(mse_all['r2'])

        rand_indices = random.sample(range(n_total), n_ga)
        rand_mask    = _build_mask(n_total, rand_indices)
        mse_rand     = train_and_evaluate_ann(
            csv_file, feature_mask=rand_mask,
            use_kfold=True, split_seed=seed, log_transform=log_transform,
            return_metrics=True,
        )
        results['random_subset']['mses'].append(mse_rand['mse'])
        _record_ranking(results['random_subset'], mse_rand)
        results['random_subset'].setdefault('maes', []).append(mse_rand['mae'])
        results['random_subset'].setdefault('r2s', []).append(mse_rand['r2'])

        mse_ga = train_and_evaluate_ann(
            csv_file, feature_mask=ga_mask,
            use_kfold=True, split_seed=seed, log_transform=log_transform,
            return_metrics=True,
        )
        results['ga_selected']['mses'].append(mse_ga['mse'])
        _record_ranking(results['ga_selected'], mse_ga)
        results['ga_selected'].setdefault('maes', []).append(mse_ga['mae'])
        results['ga_selected'].setdefault('r2s', []).append(mse_ga['r2'])

        mse_xgb = _xgb_cv_mse(csv_file, ga_mask, split_seed=seed,
                               log_transform=log_transform, return_metrics=True)
        results['xgb_ga']['mses'].append(mse_xgb['mse'])
        _record_ranking(results['xgb_ga'], mse_xgb)
        results['xgb_ga'].setdefault('maes', []).append(mse_xgb['mae'])
        results['xgb_ga'].setdefault('r2s', []).append(mse_xgb['r2'])
        if xgb_params:
            mse_xgb_tuned = _xgb_cv_mse(
                csv_file, ga_mask, split_seed=seed,
                log_transform=log_transform, params=xgb_model_params,
                return_metrics=True,
            )
            results['xgb_ga_tuned']['mses'].append(mse_xgb_tuned['mse'])
            _record_ranking(results['xgb_ga_tuned'], mse_xgb_tuned)
            results['xgb_ga_tuned'].setdefault('maes', []).append(mse_xgb_tuned['mae'])
            results['xgb_ga_tuned'].setdefault('r2s', []).append(mse_xgb_tuned['r2'])

        print(f"  Trial {trial+1:02d}/{n_trials} — "
              f"All: {mse_all['mse']:.4f}  Rand: {mse_rand['mse']:.4f}  "
              f"GA-ANN: {mse_ga['mse']:.4f}  GA-XGB: {mse_xgb['mse']:.4f}")

    # Compute summary stats
    for key in results:
        mses                  = results[key]['mses']
        if not mses:
            results[key]['mean'] = None
            results[key]['std'] = None
            continue
        results[key]['mean']  = float(np.mean(mses))
        results[key]['std']   = float(np.std(mses))
        results[key]['min']   = float(np.min(mses))
        results[key]['max']   = float(np.max(mses))
        for metric in ('maes', 'r2s'):
            if metric in results[key]:
                results[key][f'{metric[:-1]}_mean'] = float(np.mean(results[key][metric]))
                results[key][f'{metric[:-1]}_std'] = float(np.std(results[key][metric]))
        trials = results[key].pop('ranking_trials', None)
        if trials:
            # nanmean: a repository can be degenerate for one measure (all-zero
            # truth makes precision@k undefined) without invalidating the rest.
            results[key]['ranking'] = {
                name: float(np.nanmean([t[name] for t in trials]))
                for name in trials[0]
            }

    # Model-free references, scored once on the same fold structure.
    results.update(_reference_predictors(csv_file, split_seed=base_seed))

    results['n_trials']       = n_trials
    results['base_seed']       = base_seed
    results['trial_seeds']     = [trial_seed(base_seed, i) for i in range(n_trials)]
    results['n_folds']         = DEFAULT_N_FOLDS
    results['xgb_tuning']      = xgb_params
    results['metadata']        = make_metadata({
        'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed,
        'n_folds': DEFAULT_N_FOLDS, 'ga_chromosome': list(ga_chromosome),
        'xgb_tune_trials': xgb_tune_trials, 'tune_xgb': tune_xgb,
    })
    results['ga_n_features']  = n_ga
    results['total_features'] = n_total

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_json(output_path, results)
    append_run_log(
        'Task 1.1/1.2/1.5', 'src.baseline.run_baselines',
        {'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed,
         'xgb_tune_trials': xgb_tune_trials}, output_path,
        'Unified baseline comparison with raw trial metrics and tuned XGBoost.',
    )

    _print_summary(results)
    print(f"  Saved to: {output_path}")
    return results


def _record_ranking(bucket: dict, metrics: dict) -> None:
    """Score one trial's pooled out-of-fold predictions and stash the result.

    Each trial already produces a prediction for every row (the folds
    partition the data), so each trial yields one honest ranking score and the
    trials are averaged afterwards -- rather than averaging within a trial
    across folds, which for AUC would be a different and wrong quantity.
    """
    if 'y_true' not in metrics or 'y_pred' not in metrics:
        return
    from src import ranking_metrics
    bucket.setdefault('ranking_trials', []).append(
        ranking_metrics.score(metrics['y_true'], metrics['y_pred']))


def _print_summary(results: dict):
    print("\n  ┌──────────────────────────────────────────────────┐")
    print("  │  BASELINE COMPARISON SUMMARY                     │")
    print("  ├──────────────────────┬─────────────┬────────────┤")
    print("  │  Method              │  Mean MSE   │  Std Dev   │")
    print("  ├──────────────────────┼─────────────┼────────────┤")
    for label, key in [("Mean predictor  ", "mean_predictor"),
                       ("Persistence     ", "persistence"),
                       ("All Features    ", "all_features"),
                       ("Random Subset   ", "random_subset"),
                       ("GA + ANN        ", "ga_selected"),
                       ("GA + XGBoost    ", "xgb_ga"),
                       ("GA + XGB tuned  ", "xgb_ga_tuned")]:
        data = results.get(key, {})
        m    = data.get('mean', float('nan'))
        s    = data.get('std',  float('nan'))
        print(f"  │  {label}  │  {m:.4f}     │  {s:.4f}    │")
    print("  └──────────────────────┴─────────────┴────────────┘")

    # The task is prioritisation, so report it that way too. Methods that tie
    # on squared error routinely separate here.
    rows = [(lab, results.get(k, {}).get('ranking'))
            for lab, k in [("All Features  ", "all_features"),
                           ("Random Subset ", "random_subset"),
                           ("GA + ANN      ", "ga_selected"),
                           ("GA + XGBoost  ", "xgb_ga"),
                           ("GA + XGB tuned", "xgb_ga_tuned")]]
    rows = [(lab, r) for lab, r in rows if r]
    if rows:
        print()
        print("  Ranking quality (pooled out-of-fold, mean over trials)")
        print("  %-16s%10s%10s%10s%10s" % ("method", "Spear", "P@20", "NDCG@20", "AUC"))
        for lab, r in rows:
            print("  %-16s%10.3f%10.3f%10.3f%10.3f"
                  % (lab, r.get('spearman', float('nan')),
                     r.get('precision_at_20', float('nan')),
                     r.get('ndcg_at_20', float('nan')),
                     r.get('auc', float('nan'))))


if __name__ == "__main__":
    import json
    with open("data/results/ga_results.json") as f:
        ga_results = json.load(f)
    run_baselines(
        csv_file     = "data/flask_dataset.csv",
        ga_chromosome = tuple(ga_results['chromosome']),
        n_trials     = 10,
    )
