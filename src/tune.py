"""
tune.py — Optuna-based hyperparameter tuning for the ANN component.

Runs once to find the best ANN configuration for your specific repo.
Result saved to data/results/best_hyperparams.json and automatically
loaded by ann_model.py for all subsequent GA runs, baselines, and ablation.

Search space:
  lr           : log-uniform [5e-5, 5e-3]
  hidden1      : categorical [32, 64, 128]
  hidden2      : categorical [16, 32, 64]
  hidden3      : categorical [0, 8, 16, 32]  (0 = skip 3rd layer)
  dropout      : uniform [0.1, 0.5]
  weight_decay : log-uniform [1e-5, 1e-2]
  batch_size   : categorical [8, 16, 32]
  use_bn       : categorical [True, False]

Objective: minimise 5-fold stratified CV MSE, on all features by default or
on a GA-selected subset when feature_mask is given.

Usage:
  python -m src.tune --csv data/flask_dataset_clean.csv --trials 50
"""

import argparse
import json
import os
# Removed unused `import numpy as np` and `import pandas as pd`.

import optuna
from src.reproducibility import (
    DEFAULT_BASE_SEED,
    append_run_log,
    make_metadata,
    seed_everything,
    write_json,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(trial, csv_file: str, log_transform: bool, seed: int,
               feature_mask=None):
    """Optuna objective: returns 5-fold CV MSE for a given hyperparameter set.

    feature_mask tunes on a subset rather than the full feature space. The
    network is sized by these hyperparameters, so one fitted to 19 inputs is
    over-parameterised when later evaluated on the 6 the GA kept. XGBoost is
    already tuned on the GA mask (baseline.py), so without this the two are
    not being compared on equal terms.
    """
    from src.ann_model import train_and_evaluate_ann

    hp = {
        "lr":           trial.suggest_float("lr",           5e-5, 5e-3, log=True),
        "hidden1":      trial.suggest_categorical("hidden1", [32, 64, 128]),
        "hidden2":      trial.suggest_categorical("hidden2", [16, 32, 64]),
        "hidden3":      trial.suggest_categorical("hidden3", [0, 8, 16, 32]),
        "dropout":      trial.suggest_float("dropout",      0.1,  0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        "batch_size":   trial.suggest_categorical("batch_size", [8, 16, 32]),
        "use_bn":       trial.suggest_categorical("use_bn", [True, False]),
    }

    # Constraint: hidden2 must be <= hidden1; hidden3 (if used) <= hidden2
    if hp["hidden2"] > hp["hidden1"]:
        raise optuna.exceptions.TrialPruned()
    if hp["hidden3"] > 0 and hp["hidden3"] > hp["hidden2"]:
        raise optuna.exceptions.TrialPruned()

    mse = train_and_evaluate_ann(
        csv_file,
        feature_mask  = feature_mask,
        epochs        = 100,
        patience      = 15,
        use_kfold     = True,
        n_folds       = 5,
        log_transform = log_transform,
        split_seed    = seed,
        hyperparams   = hp,
    )
    return mse


def run_tuning(
    csv_file: str,
    n_trials: int       = 50,
    base_seed: int      = DEFAULT_BASE_SEED,
    log_transform: bool = True,
    output_path: str    = "data/results/best_hyperparams.json",
    feature_mask        = None,
) -> dict:
    """
    Runs Optuna study and saves best hyperparameters.

    Returns best hyperparameter dict.
    """
    seed_everything(base_seed)
    print(f"\n[TUNE] Optuna hyperparameter search — {n_trials} trials")
    print(f"  Dataset: {csv_file}")
    scope = ("all features" if feature_mask is None
             else f"{sum(feature_mask)}/{len(feature_mask)} GA-selected features")
    print(f"  Objective: minimise 5-fold CV MSE ({scope})\n")

    study = optuna.create_study(
        direction = "minimize",
        sampler   = optuna.samplers.TPESampler(seed=base_seed),
        pruner    = optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    # The first trial is always the known-good default configuration. TPE's
    # first ten trials are random, so with a small budget the search could
    # otherwise return a setting worse than the defaults -- a one-trial run
    # once drew a learning rate low enough to leave every arm at negative R2.
    # Enqueued, the tuner can only match or improve on the defaults.
    study.enqueue_trial({"lr": 0.001, "hidden1": 64, "hidden2": 32,
                         "hidden3": 16, "dropout": 0.3, "weight_decay": 1e-4,
                         "batch_size": 16, "use_bn": True})
    study.optimize(
        lambda trial: _objective(trial, csv_file, log_transform, base_seed,
                                 feature_mask=feature_mask),
        n_trials          = n_trials,
        show_progress_bar = True,
        catch             = (Exception,),
    )

    best     = study.best_params
    best_mse = study.best_value

    print(f"\n[TUNE] Best hyperparameters found:")
    for k, v in best.items():
        print(f"  {k:15s}: {v}")
    print(f"  Best CV MSE: {best_mse:.4f}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result = {
        **best,
        "best_cv_mse": float(best_mse),
        "n_trials": n_trials,
        "base_seed": base_seed,
        "metadata": make_metadata({
            'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed,
            'objective': '5-fold stratified CV MSE',
        }),
    }
    write_json(output_path, result)
    append_run_log(
        'Task 1.3', 'src.tune.run_tuning',
        {'dataset': csv_file, 'n_trials': n_trials, 'base_seed': base_seed},
        output_path, 'ANN hyperparameters tuned with deterministic Optuna seed.',
    )
    print(f"\n  Saved to: {output_path}")
    print("  ann_model.py will automatically load these on next run.\n")

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna ANN hyperparameter tuning")
    parser.add_argument("--csv",    type=str, default="data/flask_dataset_clean.csv")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--no-log", action="store_true",
                        help="Disable log-transform (not recommended)")
    args = parser.parse_args()

    run_tuning(
        csv_file      = args.csv,
        n_trials      = args.trials,
        base_seed     = args.seed,
        log_transform = not args.no_log,
    )
