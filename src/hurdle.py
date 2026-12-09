"""Two-stage (hurdle) model for a zero-inflated change-proneness target.

Why this exists. Across every corpus variant tried, the pipeline's ranking
quality has run far ahead of its regression quality: on the source-only corpus
mean AUC is 0.894 against mean R2 0.573. The model reliably knows *which*
files will be touched and is poor at *how many times*. That gap survived
adding eight process metrics, correcting the back-transform bias, and removing
the 56% of rows that were tests and documentation, so it is a property of the
estimator rather than of the data.

A single network trained on log1p(count) has to serve two incompatible jobs at
once. Most of the probability mass sits exactly at zero -- 16% to 90% of files
depending on the repository -- so squared error is minimised largely by
predicting near zero everywhere, which flattens the ordering among the files
that do change. That is the standard argument for a hurdle model (Mullahy,
J. Econometrics 1986; Cragg 1971), and it is the usual treatment for
zero-inflated counts in defect prediction.

The decomposition:

    E[y | x] = P(y > 0 | x) * E[y | y > 0, x]

Stage one is a classifier over every file: will this file be touched at all.
Stage two is a regressor trained only on the files that were touched: given
that it is touched, how often. Each stage sees a problem it can actually fit --
stage one a balanced-enough binary task, stage two a count without the zero
spike -- and the product is still an expected count, so R2, MSE and every
ranking measure remain directly comparable with the single-stage arm.

Both stages are the project's ANN, so this remains a neuro-genetic pipeline:
the genetic algorithm still chooses the feature subset and that same subset
feeds both stages.

Two practical points that decide whether this works:

  * Stage two trains on a fraction of the rows. On a repository where few
    files change there may be too few to fit, so `MIN_POSITIVE_TRAIN` falls
    back to the single-stage model rather than returning a fit nobody should
    trust. The fallback is reported, never silent.
  * Stage two's target is log1p(count) and its predictions are back-transformed
    with expm1, which estimates a conditional median rather than a mean. Duan's
    smearing factor (JASA 1983), computed on the training fold only, corrects
    that bias -- the same correction the single-stage path already applies, so
    neither arm gets a free advantage.

Evaluation pools out-of-fold predictions across folds before scoring, never
averages per-fold scores: an AUC averaged over five small folds is not the AUC
of the pooled ranking, and on sparse data the two differ materially.
"""

from __future__ import annotations

import numpy as np

from src.ann_model import _make_model, stratify_bins

# Below this many changed files in a training fold, stage two has too little to
# learn from and the single-stage model is used for that fold instead.
MIN_POSITIVE_TRAIN = 30

SEED = 42


def _as_loader(X, y, batch_size, shuffle):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32).view(-1, 1))
    # BatchNorm cannot normalise a batch of one, and a trailing singleton batch
    # is common at these sizes, so the last batch is dropped when training.
    drop_last = shuffle and len(ds) % batch_size == 1
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last)


def _fit(X, y, *, classify, epochs, batch_size, patience, lr, weight_decay,
         hidden1, hidden2, hidden3, dropout, use_bn, seed=SEED):
    """Train one network. `classify=True` gives a logit output and BCE loss."""
    import torch
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(seed)
    model = _make_model(X.shape[1], hidden1, hidden2, hidden3, dropout, use_bn)

    if classify:
        # Rebalance the positive class by its own scarcity. Without this the
        # classifier on a 90%-zero repository collapses onto the majority
        # class and the hurdle degenerates to predicting zero everywhere.
        pos = float(np.sum(y > 0))
        neg = float(len(y) - pos)
        pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)],
                                  dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        loss_fn = nn.MSELoss()

    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = _as_loader(X, y, max(2, min(batch_size, max(2, len(X) // 4))), True)

    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        total, nb = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item())
            nb += 1
        epoch_loss = total / max(nb, 1)
        # Early stopping on the training loss. There is no validation split
        # inside the fold: the outer fold is the held-out data, and carving a
        # second split out of these row counts costs more than it buys.
        if epoch_loss < best - 1e-5:
            best, bad = epoch_loss, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _predict(model, X):
    import torch
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy().ravel()


def _hyper(params=None):
    p = dict(epochs=150, batch_size=32, patience=15, lr=1e-3,
             weight_decay=1e-4, hidden1=64, hidden2=32, hidden3=16,
             dropout=0.3, use_bn=True)
    if params:
        p.update({k: v for k, v in params.items() if k in p})
    return p


def fit_predict_fold(X_tr, y_tr, X_te, *, params=None):
    """Hurdle prediction for one fold, on the original count scale.

    Returns (prediction, used_hurdle). `used_hurdle` is False when the training
    fold had too few changed files for stage two, in which case the value is
    the single-stage prediction.
    """
    import torch

    p = _hyper(params)
    pos = y_tr > 0

    if int(pos.sum()) < MIN_POSITIVE_TRAIN:
        model = _fit(X_tr, np.log1p(y_tr), classify=False, **p)
        raw = _predict(model, X_te)
        fitted = _predict(model, X_tr)
        smear = float(np.clip(np.mean(np.exp(np.log1p(y_tr) - fitted)), 0.5, 2.0))
        return np.expm1(np.maximum(raw, 0)) * smear, False

    # Stage one: will this file be touched at all.
    clf = _fit(X_tr, pos.astype(float), classify=True, **p)
    prob = torch.sigmoid(torch.tensor(_predict(clf, X_te))).numpy()

    # Stage two: given that it is touched, how often. Trained on the changed
    # rows only, which is what removes the zero spike from the regression.
    Xp, yp = X_tr[pos], y_tr[pos]
    reg = _fit(Xp, np.log1p(yp), classify=False, seed=SEED + 1, **p)
    fitted = _predict(reg, Xp)
    smear = float(np.clip(np.mean(np.exp(np.log1p(yp) - fitted)), 0.5, 2.0))
    cond = np.expm1(np.maximum(_predict(reg, X_te), 0)) * smear

    # The conditional mean is a count among files that changed, so it cannot
    # sensibly fall below one; and it is capped at the largest count seen in
    # training, which a deployed model would do anyway.
    cond = np.clip(cond, 1.0, float(yp.max()))
    return prob * cond, True


def single_stage_fold(X_tr, y_tr, X_te, *, params=None):
    """The comparator: one network on log1p(count), same smearing correction."""
    p = _hyper(params)
    model = _fit(X_tr, np.log1p(y_tr), classify=False, **p)
    fitted = _predict(model, X_tr)
    smear = float(np.clip(np.mean(np.exp(np.log1p(y_tr) - fitted)), 0.5, 2.0))
    return np.expm1(np.maximum(_predict(model, X_te), 0)) * smear


def evaluate(X, y, *, mask=None, n_folds=5, params=None, seed=SEED):
    """Pooled out-of-fold scores for the hurdle and single-stage arms.

    Both arms run on identical folds, so the paired comparison is exact.
    """
    from sklearn.metrics import r2_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import MinMaxScaler

    from src import ranking_metrics

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if mask is not None:
        idx = [i for i, b in enumerate(mask) if b]
        X = X[:, idx]

    hurdle = np.zeros(len(y))
    single = np.zeros(len(y))
    fallbacks = 0

    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in splitter.split(X, stratify_bins(y)):
        sc = MinMaxScaler()
        Xtr = sc.fit_transform(X[tr])
        # MinMaxScaler does not bound what it transforms; clipping keeps a
        # held-out extreme from being extrapolated through expm1.
        Xte = np.clip(sc.transform(X[te]), 0.0, 1.0)

        pred, used = fit_predict_fold(Xtr, y[tr], Xte, params=params)
        hurdle[te] = pred
        fallbacks += 0 if used else 1
        single[te] = single_stage_fold(Xtr, y[tr], Xte, params=params)

    out = {"n_rows": int(len(y)), "n_features": int(X.shape[1]),
           "n_nonzero": int((y > 0).sum()),
           "folds_fallen_back_to_single_stage": fallbacks}
    for name, pred in (("hurdle", hurdle), ("single_stage", single)):
        out[name] = {"r2": float(r2_score(y, pred)),
                     "mse": float(np.mean((pred - y) ** 2)),
                     "mae": float(np.mean(np.abs(pred - y)))}
        out[name].update(ranking_metrics.score(y, pred))
    return out
