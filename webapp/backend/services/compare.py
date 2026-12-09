"""Compare two analyses: side-by-side KPIs and model cards, and, for the same
repository at two dates, the files that moved in the ranking."""
from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import Analysis, FilePrediction, get_artifact
from services import analyses as svc

HOT = ("critical", "high")


def _side(s: Session, a: Analysis) -> dict:
    return {"analysis": svc.to_out(s, a), "model": get_artifact(s, a.id, "model_card"),
            "backtest": get_artifact(s, a.id, "backtest")}


def _files(s: Session, aid: str) -> dict:
    rows = s.execute(select(FilePrediction.path, FilePrediction.band, FilePrediction.percentile,
                            FilePrediction.predicted)
                     .where(FilePrediction.analysis_id == aid)).all()
    return {r[0]: {"band": r[1], "percentile": r[2], "predicted": r[3]} for r in rows}


def _move(path, fa, fb) -> dict:
    return {"path": path,
            "band_a": fa["band"] if fa else None, "band_b": fb["band"] if fb else None,
            "percentile_a": fa["percentile"] if fa else None,
            "percentile_b": fb["percentile"] if fb else None,
            "predicted_a": fa["predicted"] if fa else None,
            "predicted_b": fb["predicted"] if fb else None,
            "delta": (fb["percentile"] - fa["percentile"]) if fa and fb else None}


def compare(s: Session, A: Analysis, B: Analysis, top: int = 25) -> dict:
    # order chronologically so "a" is the earlier snapshot
    if (A.as_of and B.as_of) and B.as_of < A.as_of:
        A, B = B, A
    same = A.owner.lower() == B.owner.lower() and A.name.lower() == B.name.lower()
    out = {"a": _side(s, A), "b": _side(s, B), "same_repo": same, "files": None}
    if not same:
        return out
    fa, fb = _files(s, A.id), _files(s, B.id)
    common = sorted(set(fa) & set(fb))
    moves = [_move(p, fa[p], fb[p]) for p in common]
    up = sorted([m for m in moves if m["delta"] > 0], key=lambda m: -m["delta"])[:top]
    down = sorted([m for m in moves if m["delta"] < 0], key=lambda m: m["delta"])[:top]
    new_hot = [_move(p, fa.get(p), fb[p]) for p in fb
               if fb[p]["band"] in HOT and (p not in fa or fa[p]["band"] not in HOT)]
    new_hot.sort(key=lambda m: -(m["percentile_b"] or 0))
    resolved = [_move(p, fa[p], fb.get(p)) for p in fa
                if fa[p]["band"] in HOT and (p not in fb or fb[p]["band"] not in HOT)]
    resolved.sort(key=lambda m: -(m["percentile_a"] or 0))
    rho = None
    if len(common) >= 3:
        from scipy.stats import spearmanr
        x = np.array([fa[p]["predicted"] for p in common])
        y = np.array([fb[p]["predicted"] for p in common])
        if x.std() > 0 and y.std() > 0:
            rho = float(spearmanr(x, y).statistic)
    out["files"] = {"n_common": len(common), "rank_correlation": rho, "moved_up": up,
                    "moved_down": down, "new_hotspots": new_hot[:top], "resolved": resolved[:top]}
    return out
