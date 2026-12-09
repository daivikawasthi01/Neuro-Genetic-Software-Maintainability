"""Older-snapshot training rows, aligned to a cleaned predicted-snapshot dataset.

Round 6 mines each repository at several snapshots. The newest is the one
being predicted (snapshot_age 0) and is preprocessed exactly as before; the
older ones (age 1, 2, ...) only ever add training rows (src/lab.py
--extra-train). Their label windows all close before the predicted snapshot
begins, so nothing they carry is from the predicted period.

Alignment keeps the predicted dataset untouched, so a run with older rows and
one without score identical test rows on identical columns, and the difference
between them is the extra rows alone:
  * the constructed fc_ features are built the same row-wise way;
  * the columns are exactly the cleaned dataset's (same correlation drops);
  * each feature is clipped at the cleaned dataset's maximum, which is where
    preprocess.py's 99th-percentile clip left it.
"""
from __future__ import annotations

import pandas as pd

from src.ann_model import SNAPSHOT_COLUMN, feature_columns
from src.feature_construction import construct
from src.target import resolve as resolve_target


def align_extra(clean_main: pd.DataFrame, raw_frames) -> pd.DataFrame:
    """raw_frames: iterable of (age >= 1, raw mined DataFrame)."""
    parts = []
    for age, raw in raw_frames:
        if age < 1:
            raise ValueError("older snapshots need age >= 1, got %r" % age)
        if len(raw) == 0:
            continue
        f = construct(raw)
        f[SNAPSHOT_COLUMN] = int(age)
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=list(clean_main.columns) + [SNAPSHOT_COLUMN])
    extra = pd.concat(parts, ignore_index=True)
    cols = [c for c in clean_main.columns if c != SNAPSHOT_COLUMN]
    missing = [c for c in cols if c not in extra.columns]
    if missing:
        raise KeyError("older snapshots lack columns: %s" % missing)
    extra = extra[cols + [SNAPSHOT_COLUMN]].copy()
    feats = feature_columns(clean_main)
    for c in feats:
        extra[c] = extra[c].astype(float).clip(upper=float(clean_main[c].max()))
    target = resolve_target(clean_main)
    return extra.dropna(subset=feats + [target]).reset_index(drop=True)
