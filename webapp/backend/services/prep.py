"""src/preprocess.preprocess_dataset, split into fit and apply.

The thesis preprocesses one CSV in place. Here the same three steps are fitted
on the training rows only and then applied unchanged to every other snapshot:

  1. drop rows with a missing feature or label;
  2. clip every numeric column at its 99th percentile (upper tail only), the
     caps computed on the training rows;
  3. drop features with |Pearson r| > 0.95 to an earlier one, computed on the
     clipped training rows over the 19 features only (never loc or
     recent_commit_frequency, which are not model inputs).

Raw values are kept alongside for display.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from services.features import ORIG19

TARGET = "target_maintenance_effort"
EXTRA_NUMERIC = ("loc", "recent_commit_frequency")   # clipped like the thesis, never inputs
CORR_THRESHOLD = 0.95


@dataclass
class Prep:
    caps: dict = field(default_factory=dict)
    kept: list = field(default_factory=list)
    dropped: list = field(default_factory=list)       # [{"feature", "with": [...], "r"}]

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "Prep":
        df = train.dropna(subset=list(ORIG19) + [TARGET])
        cols = [c for c in list(ORIG19) + list(EXTRA_NUMERIC) if c in df.columns]
        caps = {c: float(df[c].quantile(0.99)) for c in cols}
        clipped = df[list(ORIG19)].astype(float).clip(upper=pd.Series(caps)[list(ORIG19)], axis=1)
        corr = clipped.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        dropped = []
        for col in upper.columns:
            hits = upper[col][upper[col] > CORR_THRESHOLD]
            if len(hits):
                dropped.append({"feature": col, "with": hits.index.tolist(),
                                "r": round(float(hits.max()), 4)})
        gone = {d["feature"] for d in dropped}
        kept = [c for c in ORIG19 if c not in gone]
        return cls(caps=caps, kept=kept, dropped=dropped)

    def apply(self, df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
        """Rows with every feature present, clipped at the training caps. Adds the raw
        values as raw_<col> columns for display."""
        subset = list(ORIG19) + ([TARGET] if require_target else [])
        out = df.dropna(subset=subset).reset_index(drop=True).copy()
        for c, cap in self.caps.items():
            if c in out.columns:
                out["raw_" + c] = out[c].astype(float)
                out[c] = out[c].astype(float).clip(upper=cap)
        return out

    def to_dict(self) -> dict:
        return {"caps": self.caps, "kept": self.kept, "dropped": self.dropped}
