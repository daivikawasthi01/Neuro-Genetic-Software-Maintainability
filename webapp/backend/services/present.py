"""Display rules: ranks, risk bands, trust grade, lift curves, insights, the treemap.

Everything here is a pure function of predictions and metadata, so it is unit
tested without training anything.
"""
from __future__ import annotations

import posixpath
from collections import defaultdict

import numpy as np

from services.features import CATEGORY, CATEGORY_NAMES, LABEL

# Risk bands by percentile of the ranking (share of files ranked at or above)
BANDS = (("critical", 5.0), ("high", 20.0), ("moderate", 50.0), ("low", 100.0))
BAND_LABEL = {"critical": "Critical", "high": "High", "moderate": "Moderate", "low": "Low"}


def band_for(top_pct: float) -> str:
    for name, edge in BANDS:
        if top_pct <= edge + 1e-9:
            return name
    return "low"


def rank_files(pred, tiebreak=None, names=None) -> dict:
    """1-based rank (1 = riskiest), top_pct (rank / n * 100), percentile (100 = riskiest)
    and band for every file. Ties in the prediction are broken by `tiebreak` (higher
    first), then by name, so the order is deterministic."""
    pred = np.asarray(pred, dtype=float)
    n = len(pred)
    tb = np.zeros(n) if tiebreak is None else np.asarray(tiebreak, dtype=float)
    nm = np.array([""] * n) if names is None else np.asarray(names, dtype=object)
    order = sorted(range(n), key=lambda i: (-pred[i], -tb[i], nm[i]))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)
    top_pct = rank / max(n, 1) * 100.0
    percentile = 100.0 - (rank - 1) / max(n, 1) * 100.0
    return {"rank": rank, "top_pct": top_pct, "percentile": percentile,
            "band": [band_for(t) for t in top_pct]}


def percentile_of(values) -> np.ndarray:
    """Percentile (0-100, 100 = largest) of every value within its own vector,
    ties sharing the mean rank."""
    from scipy.stats import rankdata
    v = np.asarray(values, dtype=float)
    if len(v) <= 1:
        return np.full(len(v), 100.0)
    return (rankdata(v, method="average") - 1) / (len(v) - 1) * 100.0


def trend_of(pred: float, actual: float) -> str:
    if pred > actual * 1.15 + 0.5:
        return "up"
    if pred < actual * 0.85 - 0.5:
        return "down"
    return "flat"


def capture(y_true, score, frac: float = 0.20) -> float | None:
    """Share of all real commits that fall in the top `frac` of files by `score`."""
    from src.ranking_metrics import recall_at_effort
    v = recall_at_effort(np.asarray(y_true, float), np.asarray(score, float), frac)
    return None if v != v else float(v)


def spearman(y_true, score) -> float | None:
    from src.ranking_metrics import spearman as _sp
    v = _sp(y_true, score)
    return None if v != v else float(v)


def r2(y_true, pred) -> float | None:
    y = np.asarray(y_true, float)
    p = np.asarray(pred, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    if len(y) < 2 or ss <= 0:
        return None
    return float(1.0 - np.sum((y - p) ** 2) / ss)


def scores(y_true, pred) -> dict:
    return {"r2": r2(y_true, pred), "spearman": spearman(y_true, pred),
            "capture20": capture(y_true, pred)}


def lift_curve(y_true, series: dict, steps: int = 50) -> list[dict]:
    """Capture curve: for x% of files checked in each series' order, the share of real
    commits caught. Includes random order (= x) and the perfect order."""
    y = np.asarray(y_true, float)
    total = y.sum()
    n = len(y)
    out = []
    orders = {k: np.argsort(-np.asarray(v, float), kind="stable") for k, v in series.items()}
    orders["perfect"] = np.argsort(-y, kind="stable")
    cums = {k: np.concatenate([[0.0], np.cumsum(y[o])]) for k, o in orders.items()}
    for s in range(steps + 1):
        x = s / steps
        k = int(round(x * n))
        row = {"x": round(x * 100, 2), "random": round(x, 4)}
        for name, c in cums.items():
            row[name] = round(float(c[k] / total), 4) if total > 0 else None
        out.append(row)
    return out


# --- trust grade --------------------------------------------------------------

GRADE_LABEL = {"A": "Strong", "B": "Good", "C": "Fair", "D": "Weak"}


def trust_grade(model: dict, persistence: dict, source: str) -> dict:
    """A-D from the ranking quality and the lift over last year's commit counts.

    A  Spearman >= 0.60 and the top-20% capture beats persistence by >= 2 points
    B  Spearman >= 0.45 and the capture is within 2 points of persistence or better
    C  Spearman >= 0.30
    D  otherwise
    A grade from cross-validation alone is capped at B: CV here uses features and
    hyperparameters selected on all training rows, so it is optimistic.
    """
    rho = model.get("spearman")
    cap = model.get("capture20")
    pcap = persistence.get("capture20")
    lift = (cap - pcap) if (cap is not None and pcap is not None) else None
    rho_v = rho if rho is not None else -1.0
    if rho_v >= 0.60 and lift is not None and lift >= 0.02:
        grade = "A"
    elif rho_v >= 0.45 and (lift is None or lift >= -0.02):
        grade = "B"
    elif rho_v >= 0.30:
        grade = "C"
    else:
        grade = "D"
    capped = False
    if source == "cv" and grade == "A":
        grade, capped = "B", True
    how = ("out-of-time backtest (trained a year earlier, scored on what then happened)"
           if source == "backtest" else "5-fold cross-validation on the training snapshot")
    expl = ("Measured by %s. Ranking quality (Spearman) %s; the top 20%% of files caught "
            "%s of real changes, against %s for last year's commit counts."
            % (how, _fmt(rho, 2), _pct(cap), _pct(pcap)))
    if capped:
        expl += " Capped at B because no backtest was possible and CV is optimistic."
    return {"grade": grade, "label": GRADE_LABEL[grade], "source": source,
            "spearman": rho, "capture20": cap, "r2": model.get("r2"),
            "persistence_capture20": pcap, "persistence_spearman": persistence.get("spearman"),
            "lift_vs_persistence": lift, "explanation": expl}


def _fmt(v, d=2):
    return "n/a" if v is None else ("%." + str(d) + "f") % v


def _pct(v):
    return "n/a" if v is None else "%.0f%%" % (100 * v)


# --- folders ------------------------------------------------------------------

def area_of(path: str, depth: int = 2) -> str:
    """The module a file belongs to for breakdowns: its first `depth` folders."""
    parts = path.split("/")[:-1]
    if not parts:
        return "(root)"
    return "/".join(parts[:depth])


def breakdown(paths, values, key_fn, extra=None) -> list[dict]:
    tot = float(np.sum(values)) or 1.0
    acc = defaultdict(lambda: {"value": 0.0, "n_files": 0})
    for p, v in zip(paths, values):
        k = key_fn(p)
        acc[k]["value"] += float(v)
        acc[k]["n_files"] += 1
    rows = [{"name": k, "predicted": round(d["value"], 3), "share": d["value"] / tot,
             "n_files": d["n_files"]} for k, d in acc.items()]
    rows.sort(key=lambda r: -r["predicted"])
    return rows


def histogram(values, bins: int = 20) -> list[dict]:
    v = np.asarray(values, float)
    if not len(v):
        return []
    hi = float(np.quantile(v, 0.995)) if len(v) > 20 else float(v.max())
    hi = max(hi, 1e-6)
    edges = np.linspace(0, hi, bins + 1)
    counts, _ = np.histogram(np.clip(v, 0, hi), bins=edges)
    return [{"lo": round(float(edges[i]), 3), "hi": round(float(edges[i + 1]), 3),
             "count": int(counts[i])} for i in range(bins)]


# --- insights -----------------------------------------------------------------

def insights(files: list[dict], importance: list[dict], trust: dict,
             by_area: list[dict], by_language: list[dict], backtest: dict | None) -> list[dict]:
    """Template sentences. Each has a kind (for an icon) and plain text."""
    out = []
    n = len(files)
    if not n:
        return out
    preds = np.array([f["predicted"] for f in files], float)
    total = preds.sum() or 1.0
    order = np.argsort(-preds)
    k20 = max(1, int(round(0.2 * n)))
    share20 = preds[order[:k20]].sum() / total
    out.append({"kind": "concentration",
                "text": "The riskiest 20%% of files (%d of %d) hold %.0f%% of the predicted "
                        "change." % (k20, n, 100 * share20)})
    # smallest share of files holding half the predicted change
    cum = np.cumsum(preds[order]) / total
    half = int(np.searchsorted(cum, 0.5) + 1)
    out.append({"kind": "concentration",
                "text": "Half of all predicted change sits in just %.0f%% of files (%d)."
                        % (100 * half / n, half)})
    if by_area:
        top = by_area[0]
        if top["share"] >= 0.15 and len(by_area) > 1:
            out.append({"kind": "folder",
                        "text": "%.0f%% of predicted change is in `%s/` (%d files)."
                                % (100 * top["share"], top["name"], top["n_files"])})
    if importance:
        names = [i["label"] for i in importance[:2]]
        if len(names) == 2:
            out.append({"kind": "driver",
                        "text": "Most of the risk is explained by %s and %s."
                                % (names[0].lower(), names[1].lower())})
        cats = defaultdict(float)
        for i in importance:
            cats[i["category"]] += i["share"]
        cat, share = max(cats.items(), key=lambda kv: kv[1])
        out.append({"kind": "category",
                    "text": "%s features account for %.0f%% of the explanation."
                            % (CATEGORY_NAMES[cat], 100 * share)})
    rising = [f for f in files if f["trend"] == "up" and f["band"] in ("critical", "high")]
    if rising:
        out.append({"kind": "trend",
                    "text": "%d high-risk file%s %s predicted to change more than last year, "
                            "e.g. `%s`." % (len(rising), "" if len(rising) == 1 else "s",
                                            "is" if len(rising) == 1 else "are",
                                            rising[0]["path"])})
    cooling = [f for f in files if f["trend"] == "down" and f["actual_last_year"] >= 5]
    if cooling:
        out.append({"kind": "trend",
                    "text": "%d file%s that changed often last year %s expected to calm down."
                            % (len(cooling), "" if len(cooling) == 1 else "s",
                               "is" if len(cooling) == 1 else "are")})
    if len(by_language) > 1:
        top = by_language[0]
        out.append({"kind": "language",
                    "text": "%s files carry %.0f%% of the predicted change."
                            % (top["name"], 100 * top["share"])})
    if backtest and backtest.get("available"):
        m = backtest["metrics"]["model"]
        p = backtest["metrics"]["persistence"]
        if m.get("capture20") is not None and p.get("capture20") is not None:
            diff = m["capture20"] - p["capture20"]
            rel = "level with" if abs(diff) < 0.01 else ("ahead of" if diff > 0 else "behind")
            out.append({"kind": "trust",
                        "text": "In the backtest the top 20%% of flagged files held %.0f%% of the "
                                "next year's changes, %s last year's commit counts (%.0f%%)."
                                % (100 * m["capture20"], rel, 100 * p["capture20"])})
    if trust["grade"] == "D":
        out.append({"kind": "warning",
                    "text": "The model ranks this repository poorly. Treat the list as a rough "
                            "hint and compare it with last year's activity."})
    return out


# --- global importance --------------------------------------------------------

def importance(phi: np.ndarray, features: list[str]) -> list[dict]:
    if phi.size == 0:
        return []
    mean_abs = np.abs(phi).mean(axis=0)
    tot = float(mean_abs.sum()) or 1.0
    rows = [{"feature": f, "label": LABEL[f], "category": CATEGORY[f],
             "mean_abs_phi": float(m), "share": float(m) / tot}
            for f, m in zip(features, mean_abs)]
    rows.sort(key=lambda r: -r["mean_abs_phi"])
    return rows


# --- treemap ------------------------------------------------------------------

def build_tree(files: list[dict]) -> dict:
    """Nested folders -> files. Leaf value = LOC (min 1). Chains of single-child
    folders are collapsed so drilling down does not stop at every empty level."""
    root = {"name": "", "path": "", "children": {}}
    for f in files:
        parts = f["path"].split("/")
        node = root
        for i, part in enumerate(parts[:-1]):
            node = node["children"].setdefault(part, {"name": part, "path": "/".join(parts[:i + 1]),
                                                      "children": {}})
        node["children"][parts[-1]] = {"leaf": f}

    def finish(node) -> dict:
        if "leaf" in node:
            f = node["leaf"]
            return {"name": posixpath.basename(f["path"]), "path": f["path"],
                    "value": max(1.0, float(f.get("loc") or 0)),
                    "predicted": round(float(f["predicted"]), 3),
                    "percentile": round(float(f["percentile"]), 2),
                    "actual": float(f["actual_last_year"]),
                    "actual_percentile": round(float(f.get("actual_percentile", 0)), 2),
                    "delta": round(float(f["percentile"]) - float(f.get("actual_percentile", 0)), 2),
                    "band": f["band"], "driver": f.get("driver_label"), "n_files": 1,
                    "children": None}
        kids = [finish(c) for c in node["children"].values()]
        # collapse a folder holding exactly one sub-folder
        while len(kids) == 1 and kids[0]["children"] is not None and node.get("path"):
            only = kids[0]
            node = {"name": node["name"] + "/" + only["name"], "path": only["path"]}
            kids = only["children"]
        value = sum(k["value"] for k in kids)
        w = [k["value"] for k in kids]
        return {"name": node["name"], "path": node["path"], "value": value,
                "predicted": round(sum(k["predicted"] for k in kids), 3),
                "percentile": round(float(np.average([k["percentile"] for k in kids], weights=w)), 2),
                "actual": sum(k["actual"] for k in kids),
                "actual_percentile": round(float(np.average([k["actual_percentile"] for k in kids],
                                                            weights=w)), 2),
                "delta": round(float(np.average([k["delta"] for k in kids], weights=w)), 2),
                "band": None, "driver": None,
                "n_files": sum(k["n_files"] for k in kids),
                "children": sorted(kids, key=lambda k: -k["value"])}

    tree = finish(root)
    tree["name"] = "(repository)"
    return tree
