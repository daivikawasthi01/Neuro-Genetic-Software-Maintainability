"""
ann_model.py

Changes in this version:
  1. weight_decay=1e-4 added to Adam optimizer — L2 regularisation prevents
     overfitting on small repo datasets (50-200 files).

  2. StratifiedKFold via target binning — bug counts are zero-inflated, so
     plain KFold can produce folds with zero bug-prone files. We bin targets
     into [0, 1, 2+] and stratify on those bins.
     Safe fold count guard added: n_folds is clamped to the minimum class
     count so StratifiedKFold never raises ValueError on tiny datasets.

  3. Flexible MaintainabilityANN — accepts hidden1, hidden2, dropout as params
     so tune.py / Optuna can search the architecture space.

  4. load_hyperparams() — reads data/results/best_hyperparams.json if it exists
     (written by tune.py).

  5. Fixed redundant second train_test_split — replaced with single split that
     keeps y_model and y_all partitioned together.

  6. verbose=False removed from ReduceLROnPlateau in get_predictions —
     this kwarg was removed in PyTorch 2.2 and raises TypeError on recent installs.

  7. best_preds None fallback in get_predictions — best_preds is initialised
     to None and only set when mse improves. If predictions are always NaN,
     best_preds stays None and np.maximum(best_preds, 0) raises TypeError.
     Fixed with a zeros fallback.

  8. Lazy torch imports — torch is imported inside each function/class that
     needs it rather than at module level. This means the dashboard tabs that
     only display saved results (GA, Baselines, Ablation, etc.) load fine even
     when torch is not installed. Only the Pipeline tab fails if torch is absent.
"""

import copy
import json
import os
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
import pandas as pd

from src.reproducibility import seed_everything

_DEFAULT_HYPERPARAMS_PATH = "data/results/best_hyperparams.json"


def hyperparams_path() -> str:
    """Resolve NEURO_HYPERPARAMS_PATH at call time, not at import.

    This was a module-level constant, which silently broke any stage that
    changes the variable after import. --retune-on-ga sets it to the
    subset-tuned file, but by then this module is imported, so every later
    evaluation went on using the full-feature hyperparameters. The re-tune
    produced different hyperparameters and then had no effect: the resulting
    MSEs were byte-identical to the untuned run.

    Worker processes do not save it either. ProcessPoolExecutor uses fork on
    Linux, so workers inherit the parent's already-imported module with the
    old value baked in, while on Windows spawn they would have re-read the
    environment -- the behaviour differed by platform.
    """
    return os.environ.get("NEURO_HYPERPARAMS_PATH", _DEFAULT_HYPERPARAMS_PATH)


# Columns present in a mined dataset that are not model inputs. The target is
# obvious; recent_commit_frequency exists solely so baseline.py can score the
# persistence reference over a window matching the label's. Letting it into the
# feature space would hand the model the persistence prediction itself, making
# the comparison against that baseline circular.
from src.target import ALL_TARGET_COLUMNS as _ALL_TARGETS
# Every target name is excluded, not just the active one: the inactive target
# is still a numeric column and would otherwise be handed to the model as a
# feature, leaking the label.
#   recent_commit_frequency  kept out so the persistence baseline is not circular
#   loc                      a size control and the rank-by-size baseline, not a
#                            predictor. Letting the search use it would
#                            re-introduce the size confound the analysis exists
#                            to test for, and measurement says it does not even
#                            help: adding loc moved mean R2 from +0.466 to
#                            +0.463 across the corpus.
#   snapshot_age             which snapshot a row comes from (see below)
SNAPSHOT_COLUMN = 'snapshot_age'
_NON_FEATURE_COLUMNS = _ALL_TARGETS + ('recent_commit_frequency', 'loc', SNAPSHOT_COLUMN)

# Multi-snapshot training (round 6). A training block may carry rows of the
# same repository mined at older snapshots: snapshot_age 0 is the snapshot
# being predicted, k > 0 the k-th older one, whose label window closed before
# the predicted snapshot began. Older rows only ever train. Every split -- the
# outer folds in lab.py, the inner CV of the GA and Optuna, the early-stopping
# carve -- validates on age-0 rows only, and drops from its training side
# every older row of a file it validates on, so no file sits on both sides of
# any split at any snapshot. Without the column every function below behaves
# exactly as before.


def snapshot_aware(train_idx, val_idx, age, names):
    """Re-split (train_idx, val_idx) so validation is age-0 rows only and no
    older row of a validated file trains. Identity when age is None."""
    train_idx, val_idx = np.asarray(train_idx), np.asarray(val_idx)
    if age is None:
        return train_idx, val_idx
    val = val_idx[age[val_idx] == 0]
    held = set(names[val])
    pool = np.concatenate([train_idx, val_idx[age[val_idx] > 0]])
    keep = np.array([not (age[i] > 0 and names[i] in held) for i in pool], dtype=bool)
    return np.sort(pool[keep]), val


@lru_cache(maxsize=8)
def _snapshot_meta_cached(csv_file: str, _mtime: float):
    df = pd.read_csv(csv_file)
    if SNAPSHOT_COLUMN not in df.columns or not (df[SNAPSHOT_COLUMN] > 0).any():
        return None
    return df[SNAPSHOT_COLUMN].values.astype(int), df['file_name'].astype(str).values


def snapshot_meta(csv_file: str):
    """(age, names) for a multi-snapshot CSV, else None."""
    try:
        mtime = os.path.getmtime(csv_file)
    except OSError:
        return None
    return _snapshot_meta_cached(csv_file, mtime)


def stratify_bins(y, n_bins: int = 3):
    """Bin a continuous target for StratifiedKFold without assuming its scale.

    The previous rule was np.clip(y, 0, 2), which suited bug-fix counts of 0-10
    but puts almost every file in the top bin once the target counts all commits
    and runs to 130. Stratification then carries no information, and because
    n_folds is reduced to the smallest class count the fold count silently
    changed with the target rather than with the data.

    Quantiles keep each bin populated whatever the range. On a heavily
    zero-inflated target the quantiles collapse to a single cut and this
    degrades to a zero / non-zero split, which is the meaningful distinction
    there anyway.
    """
    y    = np.asarray(y, dtype=float)
    cuts = np.unique(np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    if cuts.size == 0:
        return np.zeros(len(y), dtype=int)
    # right=True so a value equal to a cut falls below it. With a zero-inflated
    # target the lowest cut is itself 0, and without this every zero would be
    # pushed up into the next bin and the split would carry no information.
    raw = np.digitize(y, cuts, right=True)
    # Relabel to contiguous 0..k-1. digitize can leave a label unused, and an
    # empty bin makes np.bincount(...).min() zero, which the caller reads as a
    # class of size 0 and silently drops n_folds to 2.
    _, bins = np.unique(raw, return_inverse=True)
    return bins.astype(int)


@lru_cache(maxsize=16)
def _load_dataset(csv_file: str, _mtime: float):
    """Read a dataset once and hand back reusable arrays.

    train_and_evaluate_ann is called roughly 900 times per repository, and each
    call previously re-parsed the CSV and rebuilt the feature matrix. The cache
    key includes the file's modification time, so a regenerated dataset is
    picked up rather than served stale.
    """
    df = pd.read_csv(csv_file)
    from src.target import resolve as _resolve_target
    y_all = df[_resolve_target(df)].values.astype(np.float32)
    # Only numeric columns, target excluded; this skips string metadata such as
    # the 'repo' column that combine_datasets.py inserts.
    feature_cols = feature_columns(df)
    X_all = df[feature_cols].values.astype(np.float32)
    file_names = (df['file_name'].values if 'file_name' in df.columns
                  else df.iloc[:, 0].values)
    return X_all, y_all, feature_cols, file_names


def feature_columns(df) -> list:
    """The columns a model trains on, given a mined or processed frame.

    Several stages used to derive this independently, and each had to remember
    every column that is present but not an input. When one such column was
    added for the baselines, the lists silently diverged by one and the GA built
    chromosomes a bit longer than the feature matrix. Keeping the rule here
    means a future non-feature column only has to be named once.
    """
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in _NON_FEATURE_COLUMNS]


def load_dataset(csv_file: str):
    """Cached dataset accessor keyed on the file's current modification time."""
    try:
        mtime = os.path.getmtime(csv_file)
    except OSError:
        mtime = 0.0
    X_all, y_all, cols, names = _load_dataset(csv_file, mtime)
    return X_all.copy(), y_all.copy(), cols, names


@lru_cache(maxsize=8)
def _load_hyperparams_cached(path: str, _mtime: float) -> tuple:
    with open(path) as f:
        return tuple(sorted(json.load(f).items()))


def load_hyperparams() -> dict:
    """Load tuned hyperparameters if tune.py has been run, else return safe defaults."""
    defaults = {
        "lr": 0.001, "hidden1": 64, "hidden2": 32, "hidden3": 16,
        "dropout": 0.3, "weight_decay": 1e-4, "batch_size": 16,
        "use_bn": True,
    }
    path = hyperparams_path()
    if os.path.exists(path):
        tuned = dict(_load_hyperparams_cached(path, os.path.getmtime(path)))
        defaults.update(tuned)
        # Cap lr at 0.003 — Optuna can suggest aggressive rates (e.g. 0.009)
        # that cause ANN divergence on certain random splits, producing
        # MSE outliers that corrupt ablation/stats means.
        defaults['lr'] = min(defaults.get('lr', 0.001), 0.003)
        print(f"  [ANN] Loaded tuned hyperparams from {path} "
              f"(lr capped at {defaults['lr']:.4f})")
    return defaults


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MaintainabilityDataset:
    """Lazy-import-safe dataset wrapper. Imports torch on first instantiation."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        import torch
        from torch.utils.data import Dataset

        class _TorchDataset(Dataset):
            def __init__(self, X, y):
                self.X = torch.tensor(X, dtype=torch.float32)
                self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
            def __len__(self):
                return len(self.X)
            def __getitem__(self, idx):
                return self.X[idx], self.y[idx]

        self._inner = _TorchDataset(X, y)

    def __len__(self):
        return len(self._inner)

    def __getitem__(self, idx):
        return self._inner[idx]

    # Allow passing directly to DataLoader
    def __iter__(self):
        return iter(self._inner)


def _make_dataset(X: np.ndarray, y: np.ndarray):
    """Return a torch Dataset without requiring a top-level torch import."""
    import torch
    from torch.utils.data import Dataset

    class _DS(Dataset):
        def __init__(self, X, y):
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        def __len__(self):
            return len(self.X)
        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    return _DS(X, y)


# ---------------------------------------------------------------------------
# Network architecture
# ---------------------------------------------------------------------------

def _make_model(input_dim: int, hidden1: int = 64, hidden2: int = 32,
                hidden3: int = 16, dropout: float = 0.3, use_bn: bool = True):
    """Build the ANN: the plain MLP, or the MLP behind PLR embeddings when
    NEURO_EMBED=plr (see _with_plr)."""
    if embed_name() == "plr":
        return _with_plr(input_dim, hidden1, hidden2, hidden3, dropout, use_bn)
    return _plain_mlp(input_dim, hidden1, hidden2, hidden3, dropout, use_bn)


def _plain_mlp(input_dim: int, hidden1: int = 64, hidden2: int = 32,
               hidden3: int = 16, dropout: float = 0.3, use_bn: bool = True):
    """
    Build and return the ANN. Imports torch lazily.

    Architecture: up to 3 hidden layers with optional BatchNorm.
    hidden3=0 disables the third layer (2-layer mode for small datasets).
    BatchNorm stabilises training on varied-scale features and reduces
    sensitivity to the learning rate — especially helpful when features
    span very different numerical ranges post-MinMaxScaling.
    """
    import torch.nn as nn

    class MaintainabilityANN(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            # Layer 1
            layers.append(nn.Linear(input_dim, hidden1))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden1))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            # Layer 2
            layers.append(nn.Linear(hidden1, hidden2))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden2))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            # Layer 3 (optional — skip when hidden3 == 0)
            last_dim = hidden2
            if hidden3 and hidden3 > 0:
                layers.append(nn.Linear(hidden2, hidden3))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden3))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout / 2))  # lighter dropout on final hidden
                last_dim = hidden3
            # Output
            layers.append(nn.Linear(last_dim, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    return MaintainabilityANN()


EMBEDS = ("none", "plr")
PLR_FREQUENCIES = 8      # k in the paper
PLR_DIM = 8              # per-feature embedding width
PLR_SIGMA = 1.0          # init scale of the frequencies; inputs are in [0, 1]


def embed_name() -> str:
    """Numerical-feature embedding: NEURO_EMBED = none (default) | plr."""
    name = os.environ.get("NEURO_EMBED", "none").strip().lower() or "none"
    if name not in EMBEDS:
        raise ValueError("NEURO_EMBED must be one of %s, not %r" % (EMBEDS, name))
    return name


def _with_plr(input_dim, hidden1, hidden2, hidden3, dropout, use_bn):
    """The same MLP behind periodic (PLR) embeddings of each numeric input.

    Gorishniy, Rubachev & Babenko, "On Embeddings for Numerical Features in
    Tabular Deep Learning" (NeurIPS 2022): each scalar x_j becomes
    ReLU(W_j [sin(2*pi*c_j*x_j), cos(2*pi*c_j*x_j)]) with learned frequencies
    c_j. Plain MLPs fit smooth functions of their inputs, which is what holds
    them behind trees on tabular data with irregular, step-like targets; the
    periodic basis lets the network represent those shapes. The embedding is
    per feature, so it does not mix features before the MLP and the GA's mask
    keeps its meaning.
    """
    import math
    import torch
    import torch.nn as nn

    k, d = PLR_FREQUENCIES, PLR_DIM

    class PLR(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Parameter(torch.randn(input_dim, k) * PLR_SIGMA)
            # one small linear map per feature, as a batched weight tensor
            self.w = nn.Parameter(torch.randn(input_dim, 2 * k, d) / math.sqrt(2 * k))
            self.b = nn.Parameter(torch.zeros(input_dim, d))

        def forward(self, x):                       # x: (batch, input_dim)
            v = 2 * math.pi * self.c[None] * x[..., None]          # (B, F, k)
            e = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)     # (B, F, 2k)
            e = torch.einsum("bfi,fid->bfd", e, self.w) + self.b    # (B, F, d)
            return torch.relu(e).flatten(1)                         # (B, F*d)

    mlp = _plain_mlp(input_dim * d, hidden1, hidden2, hidden3, dropout, use_bn)
    return nn.Sequential(PLR(), mlp)


# Keep the class name accessible for any code that imports it directly
def MaintainabilityANN(input_dim, hidden1=64, hidden2=32, hidden3=16,
                       dropout=0.3, use_bn=True):
    return _make_model(input_dim, hidden1, hidden2, hidden3, dropout, use_bn)


# ---------------------------------------------------------------------------
# Internal: train + eval on a single (pre-split, pre-scaled) fold
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Input transformation, loss and the stopping protocol
# ---------------------------------------------------------------------------
#
# All three are read from environment variables rather than arguments, for the
# same reason the target is (src/target.py): evaluation fans out through
# process pools in the GA and the tuner, and an environment variable reaches
# every worker without threading a new argument through each call site.

class _LogStandardScaler:
    """Sign-aware log1p, then standardise.

    Most process features are heavy-tailed counts (churn, commit counts,
    Halstead effort). Min-max scaling a heavy-tailed column squeezes almost
    every row into a sliver near zero and leaves the network to resolve
    differences it can barely see; a log first spreads them out.
    """

    def __init__(self):
        from sklearn.preprocessing import StandardScaler
        self._scaler = StandardScaler()

    @staticmethod
    def _log(X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))

    def fit_transform(self, X):
        return self._scaler.fit_transform(self._log(X)).astype(np.float32)

    def transform(self, X):
        return self._scaler.transform(self._log(X)).astype(np.float32)


def input_transform() -> str:
    """minmax (the historical default), log_standard or quantile."""
    return os.environ.get("NEURO_INPUT_TRANSFORM", "minmax").strip().lower()


def make_scaler(n_train: int | None = None):
    """A fresh, unfitted input transformer. Always fit on training rows only."""
    kind = input_transform()
    if kind == "minmax":
        return MinMaxScaler()
    if kind == "log_standard":
        return _LogStandardScaler()
    if kind == "quantile":
        from sklearn.preprocessing import QuantileTransformer
        n_q = max(10, min(1000, int(n_train or 1000)))
        return QuantileTransformer(n_quantiles=n_q, output_distribution="normal",
                                   subsample=10 ** 9, random_state=0)
    raise ValueError("NEURO_INPUT_TRANSFORM must be minmax, log_standard or "
                     "quantile, not %r" % kind)


LOSSES = ("log_mse", "poisson", "sqrt_mse", "raw_mse")


def loss_name() -> str:
    """Training loss. log_mse (MSE on log1p) is the historical default.

    poisson   Poisson deviance on the raw count, network predicts log-rate.
    sqrt_mse  MSE on sqrt(count), the variance-stabilising transform for
              counts; back-transformed as p^2 + residual variance (delta
              method), which is gentler on the high-count tail than log1p.
    raw_mse   MSE on the raw count: optimises exactly what R2 scores.
    """
    return os.environ.get("NEURO_LOSS", "log_mse").strip().lower()


def honest_stopping() -> bool:
    """Early-stop on rows carved from the training data, never the scored rows.

    The historical protocol handed the scored rows to the trainer as its
    validation set, stopped on them, and reported the best epoch's error on
    them: a maximum over up to 100 epochs, selected on the very rows being
    scored. On by default; NEURO_HONEST_STOP=0 restores the old behaviour so
    the size of the optimism can be measured.
    """
    return os.environ.get("NEURO_HONEST_STOP", "1").strip().lower() not in (
        "0", "false", "no", "off", "")


STOP_FRACTION = 0.15
PRED_CAP_FACTOR = 2.0


def refit_enabled() -> bool:
    """NEURO_REFIT=1: after honest stopping picks the epoch, retrain a fresh
    network on all training rows (fit + stop) for that many epochs."""
    return os.environ.get("NEURO_REFIT", "0") == "1"


def stopping_split(y_original, seed: int, fraction: float = STOP_FRACTION,
                   age=None, names=None):
    """(fit_idx, stop_idx) into a training block; stop_idx is None if too small.

    With age/names (a multi-snapshot block) the stopping rows are drawn from
    age-0 rows only, and older rows of the stopping files leave the fit set.
    """
    if age is not None:
        age = np.asarray(age)
        cur = np.flatnonzero(age == 0)
        f, s = stopping_split(np.asarray(y_original, float)[cur], seed, fraction)
        if s is None:
            return np.arange(len(age)), None
        rest = np.setdiff1d(np.arange(len(age)), cur[s])
        fit, stop = snapshot_aware(rest, cur[s], age, np.asarray(names))
        return fit, stop
    y = np.asarray(y_original, dtype=float)
    idx = np.arange(len(y))
    n_stop = max(2, int(round(fraction * len(y))))
    if len(y) - n_stop < 8:
        return idx, None
    try:
        fit_idx, stop_idx = train_test_split(idx, test_size=n_stop,
                                             random_state=seed,
                                             stratify=stratify_bins(y))
    except ValueError:
        fit_idx, stop_idx = train_test_split(idx, test_size=n_stop,
                                             random_state=seed)
    return np.sort(fit_idx), np.sort(stop_idx)


def fold_arrays(X_all, y_all, y_model, train_idx, val_idx, seed: int,
                age=None, names=None):
    """Scaled arrays for one fold, with the stopping set carved from training.

    Returns (X_fit, y_fit_model, X_val, y_val, X_stop, y_stop); the last two
    are None when honest stopping is off or the fold is too small for it.
    The transformer is fit on the fitting rows alone.
    """
    train_idx = np.asarray(train_idx)
    stop_rows = None
    if honest_stopping():
        fit_i, stop_i = stopping_split(
            y_all[train_idx], seed,
            age=None if age is None else age[train_idx],
            names=None if names is None else names[train_idx])
        if stop_i is not None:
            stop_rows = train_idx[stop_i]
            train_idx = train_idx[fit_i]
    scaler = make_scaler(len(train_idx))
    X_fit = scaler.fit_transform(X_all[train_idx])
    X_val = scaler.transform(X_all[val_idx])
    if stop_rows is None:
        return X_fit, y_model[train_idx], X_val, y_all[val_idx], None, None
    return (X_fit, y_model[train_idx], X_val, y_all[val_idx],
            scaler.transform(X_all[stop_rows]), y_all[stop_rows])


def _train_fold(
    X_train, y_train_transformed,
    X_val,   y_val_original,
    epochs, batch_size, patience, log_transform,
    lr: float = 0.001, hidden1: int = 64, hidden2: int = 32, hidden3: int = 16,
    dropout: float = 0.3, weight_decay: float = 1e-4, use_bn: bool = True,
    divergence_cap: float = None,
    return_metrics: bool = False,
    X_stop=None, y_stop_original=None,
    loss: str | None = None,
) -> float | dict:
    """
    Train on (X_train, y_train_transformed) and evaluate on (X_val, y_val_original).
    If log_transform=True, predictions are back-transformed with expm1 before MSE.
    Returns validation MSE on original scale.

    divergence_cap: if None, computed as 4× the naive-predictor MSE on y_val_original
    (predicting the training mean). This is data-adaptive and more principled than a
    hardcoded constant — a cap of 4× naive MSE flags diverged runs without penalising
    legitimate high-MSE outcomes on imbalanced splits.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim

    # Compute adaptive cap: 4× the MSE of always predicting the training-set mean
    if divergence_cap is None:
        # The naive predictor is the training-fold mean, as the docstring says.
        # It previously used the validation mean, which is information the model
        # does not have and makes the cap slightly tighter than intended.
        y_train_original = (np.expm1(y_train_transformed) if log_transform
                            else y_train_transformed)
        train_mean     = float(np.mean(y_train_original))
        naive_mse      = float(np.mean((y_val_original - train_mean) ** 2))
        divergence_cap = max(4.0 * naive_mse, 2.0)  # floor at 2.0 for tiny datasets

    input_dim = X_train.shape[1]
    model     = _make_model(input_dim, hidden1=hidden1, hidden2=hidden2,
                             hidden3=hidden3, dropout=dropout, use_bn=use_bn)
    criterion = nn.MSELoss()
    loss = (loss or loss_name())
    if loss not in LOSSES:
        raise ValueError("loss must be one of %s, not %r" % (LOSSES, loss))
    poisson = (loss == "poisson")
    sqrt_loss = (loss == "sqrt_mse")
    raw_loss = (loss == "raw_mse")
    alt_loss = poisson or sqrt_loss or raw_loss
    train_criterion = criterion
    if alt_loss:
        # Every alternative loss works from the raw count. Callers hand over
        # log1p(y) when log_transform is set, so undo that here rather than
        # changing every call site.
        y_fit_raw = (np.expm1(y_train_transformed) if log_transform
                     else np.asarray(y_train_transformed, dtype=float))
        y_fit_raw = np.clip(y_fit_raw, 0.0, None)
        last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        if poisson:
            # Poisson deviance, predicting the log of the rate. Estimates the
            # conditional MEAN directly, so no smearing correction is needed.
            train_criterion = nn.PoissonNLLLoss(log_input=True, full=False)
            init = float(np.log(max(float(np.mean(y_fit_raw)), 1e-3)))
        elif sqrt_loss:
            y_fit_raw = np.sqrt(y_fit_raw)
            init = float(np.mean(y_fit_raw))
        else:
            init = float(np.mean(y_fit_raw))
        with torch.no_grad():
            last.bias.fill_(init)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # Tensors are built once per fold and mini-batches are taken by index.
    # The previous implementation wrapped these in torch DataLoaders, which on
    # datasets of 36-1000 rows spend far more time in Python dispatch than in
    # the arithmetic itself. Batch size, shuffling and update count are
    # unchanged, so the optimisation trajectory is the same.
    Xtr = torch.as_tensor(X_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_fit_raw if alt_loss else y_train_transformed,
                          dtype=torch.float32).view(-1, 1)
    Xva = torch.as_tensor(X_val, dtype=torch.float32)
    yva = torch.as_tensor(y_val_original, dtype=torch.float32).view(-1, 1)
    n_train = Xtr.shape[0]

    honest = X_stop is not None and y_stop_original is not None and len(X_stop) > 0
    if honest:
        # The epoch is chosen on rows carved from the training data; the scored
        # rows are predicted exactly once, by the weights of the chosen epoch.
        Xmon = torch.as_tensor(X_stop, dtype=torch.float32)
        ymon = torch.as_tensor(y_stop_original, dtype=torch.float32).view(-1, 1)
    else:
        Xmon, ymon = Xva, yva
    # Monitor batch boundaries match the old DataLoader exactly, because
    # epoch_mse is averaged over batches rather than samples.
    val_slices = [slice(s, min(s + batch_size, Xmon.shape[0]))
                  for s in range(0, Xmon.shape[0], batch_size)]
    n_val_batches = max(1, len(val_slices))

    # Predictions are capped at PRED_CAP_FACTOR times the largest count among
    # the training rows. With honest stopping nothing protects a network from
    # extrapolating on a held-out row whose features lie outside the training
    # range, and expm1 of a large output explodes: on zod one ensemble member
    # predicted 415 commits for a file when the busiest training file had 48,
    # taking that fold from R2 +0.72 to -6.0. The old protocol hid this by
    # picking whichever epoch looked best on the scored rows themselves.
    y_train_max = float(np.max(np.expm1(y_train_transformed) if log_transform
                               else y_train_transformed)) if len(y_train_transformed) else 0.0
    pred_cap = max(1.0, PRED_CAP_FACTOR * y_train_max)

    def to_count(raw, smear_factor):
        return _uncapped(raw, smear_factor).clamp(min=0.0, max=pred_cap)

    def _uncapped(raw, smear_factor):
        if poisson:
            return torch.exp(raw.clamp(max=15.0))
        if sqrt_loss:
            # E[Y] = E[S]^2 + Var(S): smear_factor carries the residual variance.
            return raw.clamp(min=0) ** 2 + smear_factor
        if raw_loss:
            return raw.clamp(min=0)
        if log_transform:
            return torch.expm1(raw.clamp(min=0)) * smear_factor
        return raw

    best_state = None
    best_smear = 1.0

    best_mse      = float('inf')
    best_preds    = None
    best_targets  = None
    epochs_no_imp = 0

    best_epoch = -1
    lr_hist = []           # learning rate in force during each epoch
    for epoch in range(epochs):
        lr_hist.append(optimizer.param_groups[0]["lr"])
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            if idx.numel() < 2:
                continue          # BatchNorm needs more than one sample
            pred = model(Xtr[idx])
            loss_value = train_criterion(pred, ytr[idx])
            optimizer.zero_grad()
            loss_value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()

        # Duan's smearing factor, from the training fold only.
        #
        # expm1 of a log-scale fit estimates the conditional MEDIAN, not the
        # mean, so back-transformed predictions are systematically low and the
        # bias grows with residual spread (Duan 1983, JASA 78(383):605-610).
        # The correction multiplies by the mean of exp(residual) on the
        # training data. Computed after eval() so dropout and batch-norm do not
        # distort the residuals, inside the epoch loop because they change as
        # the model trains, and on the training fold alone so nothing leaks
        # from the validation rows. Clamped because an early, badly-fit epoch
        # can produce an extreme factor that would swamp the prediction.
        smear = 1.0
        if sqrt_loss:
            # Residual variance on the sqrt scale, from the training rows only.
            with torch.no_grad():
                smear = float(((ytr - model(Xtr)) ** 2).mean())
        elif log_transform and not alt_loss:
            with torch.no_grad():
                smear = float(torch.exp(ytr - model(Xtr)).mean().clamp(0.5, 2.0))
        val_loss = 0.0
        batch_preds = [] if (return_metrics and not honest) else None
        with torch.no_grad():
            for sl in val_slices:
                raw_preds = to_count(model(Xmon[sl]), smear)
                val_loss += criterion(raw_preds, ymon[sl]).item()
                if batch_preds is not None:
                    batch_preds.append(raw_preds)

        epoch_mse = val_loss / n_val_batches
        scheduler.step(epoch_mse)

        if epoch_mse < best_mse:
            best_mse = epoch_mse
            best_epoch = epoch
            if honest:
                best_state = copy.deepcopy(model.state_dict())
                best_smear = smear
            elif return_metrics:
                best_preds   = torch.cat(batch_preds).numpy().ravel().astype(float)
                best_targets = yva.numpy().ravel().astype(float)
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= patience:
                break

    refit = (honest and refit_enabled() and log_transform and not alt_loss
             and best_epoch >= 0)
    if refit:
        # Refit on every training row. The stopping rows only had to pick the
        # epoch; once it is picked, holding them out just starves the network.
        # Measured: bagging, which cuts the unique rows each member sees to
        # ~63%, cost the robust GA 0.09 R2 (16 of 20 folds, p = 0.019), so
        # these networks are on the steep part of their learning curve. A
        # fresh network trains for the chosen number of epochs on fit + stop
        # rows, replaying the learning-rate schedule stage one followed. The
        # scored rows are still predicted exactly once.
        Xall = torch.cat([Xtr, Xmon])
        yall = torch.cat([ytr, torch.log1p(ymon.clamp(min=0))])
        model = _make_model(input_dim, hidden1=hidden1, hidden2=hidden2,
                            hidden3=hidden3, dropout=dropout, use_bn=use_bn)
        optimizer = optim.Adam(model.parameters(), lr=lr_hist[0],
                               weight_decay=weight_decay)
        n_all = Xall.shape[0]
        for epoch in range(best_epoch + 1):
            for group in optimizer.param_groups:
                group["lr"] = lr_hist[epoch]
            model.train()
            perm = torch.randperm(n_all)
            for start in range(0, n_all, batch_size):
                idx = perm[start:start + batch_size]
                if idx.numel() < 2:
                    continue
                loss_value = criterion(model(Xall[idx]), yall[idx])
                optimizer.zero_grad()
                loss_value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            best_smear = float(torch.exp(yall - model(Xall)).mean().clamp(0.5, 2.0))
        # the cap now covers the stopping rows too, which are training rows
        pred_cap = max(pred_cap, PRED_CAP_FACTOR * float(ymon.max()))
        best_state = None

    if honest:
        # Score the scored rows once, with the weights of the chosen epoch.
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            preds_t = to_count(model(Xva), best_smear)
        best_preds = preds_t.numpy().ravel().astype(float)
        best_targets = yva.numpy().ravel().astype(float)
        best_mse = float(np.mean((best_preds - best_targets) ** 2))
        if not np.isfinite(best_mse):
            best_mse = float("nan")

    # Guard: if ANN diverged (NaN or above the adaptive cap), return the cap.
    if best_mse != best_mse or best_mse > divergence_cap:
        best_mse = divergence_cap

    if not return_metrics:
        return best_mse

    from sklearn.metrics import mean_absolute_error, r2_score
    if best_preds is None or best_targets is None:
        best_preds = np.full(len(y_val_original), float(np.mean(y_val_original)))
        best_targets = np.asarray(y_val_original, dtype=float)
    # The prediction vectors are carried out alongside the scalars. Every
    # ranking measure -- Spearman, precision@k, NDCG, AUC -- needs them, and
    # they used to die here as locals. Adding keys is safe: callers index
    # 'mse' / 'mae' / 'r2' by name.
    return {
        "mse": float(best_mse),
        "mae": float(mean_absolute_error(best_targets, best_preds)),
        "r2": float(r2_score(best_targets, best_preds)) if len(best_targets) > 1 else 0.0,
        "y_true": best_targets,
        "y_pred": best_preds,
    }


# ---------------------------------------------------------------------------
# Public: train and evaluate
# ---------------------------------------------------------------------------

def train_and_evaluate_ann(
    csv_file: str,
    feature_mask = None,
    epochs: int       = 100,
    batch_size: int   = None,
    patience: int     = 15,
    split_seed: int   = 42,
    use_kfold: bool   = False,
    n_folds: int      = 5,
    log_transform: bool = True,
    hyperparams: dict = None,
    return_metrics: bool = False,
) -> float | dict:
    """
    Returns validation MSE (on original bug-count scale).

    use_kfold=False  — single 80/20 split with fixed seed (fast, used by GA)
    use_kfold=True   — stratified k-fold CV, returns mean MSE (reliable, for final evals)
    log_transform    — train on log1p(y), evaluate on expm1(pred) vs y
    hyperparams      — if None, loads from best_hyperparams.json (written by tune.py)
    """
    # NEURO_LEARNER=tabpfn: the GA's fitness uses TabPFN on identical splits
    # instead of training an MLP (src/tabpfn_model.py). Only the scalar MSE
    # path is supported, which is all the GA asks for.
    if os.environ.get("NEURO_LEARNER", "ann") == "tabpfn" and not return_metrics:
        from src.tabpfn_model import cv_mse
        return cv_mse(csv_file, feature_mask, split_seed, use_kfold, n_folds)

    seed_everything(split_seed)
    hp = load_hyperparams()
    if hyperparams:
        hp.update(hyperparams)
    if batch_size is None:
        batch_size = hp['batch_size']

    X_all, y_all, feature_cols, _ = load_dataset(csv_file)
    meta = snapshot_meta(csv_file)
    age, names = meta if meta is not None else (None, None)

    if feature_mask is not None:
        mask_indices = [i for i, v in enumerate(feature_mask) if v == 1]
        X_all = X_all[:, mask_indices]

    y_model = np.log1p(y_all) if log_transform else y_all.copy()

    if use_kfold:
        y_bins = stratify_bins(y_all)

        min_class_count = int(np.bincount(y_bins).min())
        n_folds_safe    = max(2, min(n_folds, len(X_all), min_class_count))
        if n_folds_safe < n_folds:
            print(f"  [ANN] Warning: reduced n_folds {n_folds} -> {n_folds_safe} "
                  f"(min class count = {min_class_count})")

        skf       = StratifiedKFold(n_splits=n_folds_safe, shuffle=True,
                                    random_state=split_seed)
        fold_results = []

        if age is None:
            splits = list(skf.split(X_all, y_bins))
        else:
            # folds over the predicted snapshot's rows; older rows train only
            cur = np.flatnonzero(age == 0)
            cur_bins = stratify_bins(y_all[cur])
            k = max(2, min(n_folds, int(np.bincount(cur_bins).min())))
            splits = [snapshot_aware(np.setdiff1d(np.arange(len(age)), cur[b]),
                                     cur[b], age, names)
                      for _, b in StratifiedKFold(n_splits=k, shuffle=True,
                                                  random_state=split_seed
                                                  ).split(cur, cur_bins)]
        for fold_index, (train_idx, val_idx) in enumerate(splits):
            seed_everything(split_seed + fold_index)
            X_tr, y_tr_m, X_va, y_va_orig, X_st, y_st = fold_arrays(
                X_all, y_all, y_model, train_idx, val_idx, split_seed + fold_index,
                age=age, names=names)

            fold_results.append(_train_fold(
                X_tr, y_tr_m, X_va, y_va_orig,
                epochs, batch_size, patience, log_transform,
                lr=hp['lr'], hidden1=hp['hidden1'], hidden2=hp['hidden2'],
                hidden3=hp.get('hidden3', 16), dropout=hp['dropout'],
                weight_decay=hp['weight_decay'], use_bn=hp.get('use_bn', True),
                return_metrics=return_metrics,
                X_stop=X_st, y_stop_original=y_st,
            ))

        if return_metrics:
            out = {
                key: float(np.mean([result[key] for result in fold_results]))
                for key in ("mse", "mae", "r2")
            }
            # Predictions are concatenated across folds rather than averaged.
            # Every row appears exactly once, in some fold's validation set, so
            # this is the out-of-fold prediction vector for the whole dataset.
            # Rank measures must be computed on it rather than averaged
            # per-fold: an AUC averaged over five small folds is not the AUC of
            # the pooled ranking, and on sparse data the two can differ sharply.
            out["y_true"] = np.concatenate([r["y_true"] for r in fold_results])
            out["y_pred"] = np.concatenate([r["y_pred"] for r in fold_results])
            return out
        return float(np.mean(fold_results))

    else:
        idx = np.arange(len(X_all))
        tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=split_seed)
        tr_idx, va_idx = snapshot_aware(tr_idx, va_idx, age, names)

        X_tr, y_tr_m, X_va, y_va_orig, X_st, y_st = fold_arrays(
            X_all, y_all, y_model, tr_idx, va_idx, split_seed, age=age, names=names)

        return _train_fold(
            X_tr, y_tr_m, X_va, y_va_orig,
            epochs, batch_size, patience, log_transform,
            lr=hp['lr'], hidden1=hp['hidden1'], hidden2=hp['hidden2'],
            hidden3=hp.get('hidden3', 16), dropout=hp['dropout'],
            weight_decay=hp['weight_decay'], use_bn=hp.get('use_bn', True),
            return_metrics=return_metrics,
            X_stop=X_st, y_stop_original=y_st,
        )


# ---------------------------------------------------------------------------
# Public: get per-sample predictions for visualisation
# ---------------------------------------------------------------------------

def get_predictions(
    csv_file: str,
    feature_mask = None,
    split_seed: int     = 42,
    log_transform: bool = True,
    hyperparams: dict   = None,
) -> tuple:
    """
    Trains a final model on 80% of data and returns predictions on the 20% holdout.
    Returns: (file_names, y_true, y_pred, mse)
    Used by the Streamlit dashboard to display per-file risk scores.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader

    hp = load_hyperparams()
    if hyperparams:
        hp.update(hyperparams)

    X_all, y_all, feature_cols, files = load_dataset(csv_file)

    if feature_mask is not None:
        mask_indices = [i for i, v in enumerate(feature_mask) if v == 1]
        X_all = X_all[:, mask_indices]

    y_model = np.log1p(y_all) if log_transform else y_all.copy()

    idx = np.arange(len(X_all))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=split_seed)

    X_tr, X_va  = X_all[tr_idx], X_all[va_idx]
    y_tr_m      = y_model[tr_idx]
    y_va_orig   = y_all[va_idx]
    files_val   = files[va_idx]

    scaler = MinMaxScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_va   = scaler.transform(X_va)

    model     = _make_model(X_tr.shape[1], hp['hidden1'], hp['hidden2'],
                            hp.get('hidden3', 16), hp['dropout'],
                            hp.get('use_bn', True))
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=hp['lr'],
                           weight_decay=hp['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    train_loader = DataLoader(
        _make_dataset(X_tr, y_tr_m),
        batch_size=hp['batch_size'], shuffle=True
    )

    best_mse, no_imp, best_preds = float('inf'), 0, None

    for _ in range(150):
        model.train()
        for bX, by in train_loader:
            loss = criterion(model(bX), by)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            X_va_t = torch.tensor(X_va, dtype=torch.float32)
            raw    = model(X_va_t)
            preds  = (torch.expm1(raw.clamp(min=0)).squeeze().numpy()
                      if log_transform else raw.squeeze().numpy())
            mse    = float(np.mean((preds - y_va_orig) ** 2))

        scheduler.step(mse)
        if mse < best_mse:
            best_mse, no_imp, best_preds = mse, 0, preds.copy()
        else:
            no_imp += 1
            if no_imp >= 15:
                break

    if best_preds is None:
        best_preds = np.zeros_like(y_va_orig)

    return files_val, y_va_orig, np.maximum(best_preds, 0), best_mse


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    csv = "data/flask_dataset.csv"
    print("Single split MSE:", train_and_evaluate_ann(csv, use_kfold=False))
    print("5-fold CV MSE:  ", train_and_evaluate_ann(csv, use_kfold=True))
