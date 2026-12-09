"""PDF report (reportlab) and the README badge (SVG).

Pages: cover with KPIs and trust grade, insights and top files, a treemap of
the repository, the model card, the backtest, and the limitations.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from services.features import CATEGORY, CATEGORY_NAMES, LABEL

# ColorBrewer YlOrBr: sequential and colour-blind safe
RISK_STOPS = ["#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#8c2d04"]
BAND_COLOR = {"critical": "#8c2d04", "high": "#ec7014", "moderate": "#fec44f", "low": "#fff7bc"}
BAND_LABEL = {"critical": "Critical", "high": "High", "moderate": "Moderate", "low": "Low"}
CAT_COLOR = {"A": "#4c72b0", "B": "#55a868", "C": "#8172b2"}
INDIGO = colors.HexColor("#4f46e5")


def risk_color(pct: float):
    pct = max(0.0, min(100.0, pct or 0.0)) / 100.0
    i = min(len(RISK_STOPS) - 2, int(pct * (len(RISK_STOPS) - 1)))
    t = pct * (len(RISK_STOPS) - 1) - i
    a, b = colors.HexColor(RISK_STOPS[i]), colors.HexColor(RISK_STOPS[i + 1])
    return colors.Color(a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t,
                        a.blue + (b.blue - a.blue) * t)


def _f(v, d=2):
    return "–" if v is None else ("%." + str(d) + "f") % v


def _pct(v):
    return "–" if v is None else "%.0f%%" % (100 * v)


# --- squarified treemap ------------------------------------------------------------------
def _worst(row, w):
    s = sum(row)
    if s <= 0 or w <= 0:
        return float("inf")
    return max(max(w * w * r / (s * s), (s * s) / (w * w * r)) for r in row if r > 0)


def squarify(values, x, y, w, h):
    """Rectangles (x, y, w, h) for values (already sorted descending), filling the box."""
    total = float(sum(values))
    if total <= 0 or not values:
        return []
    areas = [v * w * h / total for v in values]
    rects, row, rest = [], [], list(areas)
    while rest:
        short = min(w, h)
        nxt = rest[0]
        if not row or _worst(row + [nxt], short) <= _worst(row, short):
            row.append(nxt)
            rest.pop(0)
            continue
        x, y, w, h = _layout(row, x, y, w, h, rects)
        row = []
    if row:
        _layout(row, x, y, w, h, rects)
    return rects


def _layout(row, x, y, w, h, rects):
    s = sum(row)
    if w >= h:                       # column on the left
        cw = s / h if h else 0
        cy = y
        for r in row:
            rh = r / cw if cw else 0
            rects.append((x, cy, cw, rh))
            cy += rh
        return x + cw, y, w - cw, h
    rh = s / w if w else 0           # row at the bottom
    cx = x
    for r in row:
        rw = r / rh if rh else 0
        rects.append((cx, y, rw, rh))
        cx += rw
    return x, y + rh, w, h - rh


def treemap_drawing(tree: dict, width: float, height: float) -> Drawing:
    d = Drawing(width, height)
    kids = [k for k in (tree.get("children") or []) if k["value"] > 0][:40]
    rects = squarify([k["value"] for k in kids], 0, 0, width, height)
    for node, (x, y, w, h) in zip(kids, rects):
        sub = [c for c in (node.get("children") or []) if c["value"] > 0][:60]
        if sub and w > 30 and h > 30:
            for c, (sx, sy, sw, sh) in zip(sub, squarify([c["value"] for c in sub], x, y, w, h)):
                d.add(Rect(sx, sy, sw, sh, fillColor=risk_color(c["percentile"]),
                           strokeColor=colors.white, strokeWidth=0.4))
        else:
            d.add(Rect(x, y, w, h, fillColor=risk_color(node["percentile"]),
                       strokeColor=colors.white, strokeWidth=0.4))
        d.add(Rect(x, y, w, h, fillColor=None, strokeColor=colors.HexColor("#1f2937"),
                   strokeWidth=1.2))
        if w > 50 and h > 14:
            label = node["name"] if len(node["name"]) * 4.6 < w - 6 else node["name"][: int((w - 6) / 4.6)]
            d.add(Rect(x + 1.5, y + h - 12, min(w - 3, len(label) * 4.7 + 6), 10.5,
                       fillColor=colors.Color(1, 1, 1, 0.85), strokeColor=None))
            d.add(String(x + 4, y + h - 9.5, label, fontName="Helvetica-Bold", fontSize=7.5,
                         fillColor=colors.HexColor("#111827")))
    return d


def legend_drawing(width: float) -> Drawing:
    d = Drawing(width, 22)
    n = 40
    seg = (width - 140) / n
    for i in range(n):
        d.add(Rect(70 + i * seg, 8, seg + 0.3, 8, fillColor=risk_color(100 * i / (n - 1)),
                   strokeColor=None))
    d.add(String(0, 9, "low risk", fontSize=7.5, fontName="Helvetica"))
    d.add(String(width - 64, 9, "high risk", fontSize=7.5, fontName="Helvetica"))
    d.add(String(70, 0, "colour = predicted-risk percentile (loc-weighted), area = lines of code",
                 fontSize=6.5, fontName="Helvetica", fillColor=colors.HexColor("#6b7280")))
    return d


def lift_drawing(lift: list[dict], width: float, height: float) -> Drawing:
    d = Drawing(width, height)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 36, 26, width - 150, height - 40
    series = [("model", "ChangeRadar", INDIGO), ("persistence", "Last year's commits",
                                                 colors.HexColor("#d97706")),
              ("random", "Random order", colors.HexColor("#9ca3af")),
              ("perfect", "Perfect order", colors.HexColor("#10b981"))]
    data, used = [], []
    for key, label, col in series:
        pts = [(p["x"], 100 * p[key]) for p in lift if p.get(key) is not None]
        if pts:
            data.append(pts)
            used.append((label, col))
    lp.data = data
    for i, (_, col) in enumerate(used):
        lp.lines[i].strokeColor = col
        lp.lines[i].strokeWidth = 1.6 if i == 0 else 1.1
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax, lp.xValueAxis.valueStep = 0, 100, 20
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax, lp.yValueAxis.valueStep = 0, 100, 20
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    d.add(lp)
    d.add(Line(36 + (width - 150) * 0.2, 26, 36 + (width - 150) * 0.2, height - 14,
               strokeColor=colors.HexColor("#e5e7eb"), strokeDashArray=[2, 2]))
    d.add(String(36, 8, "% of files checked (riskiest first)  →  % of real changes caught",
                 fontSize=7, fillColor=colors.HexColor("#6b7280")))
    for i, (label, col) in enumerate(used):
        y = height - 24 - i * 13
        d.add(Line(width - 104, y + 3, width - 90, y + 3, strokeColor=col, strokeWidth=2))
        d.add(String(width - 86, y, label, fontSize=7.5))
    return d


def build_pdf(data: dict, tree: dict | None) -> bytes:
    a = data["analysis"]
    s = a.get("summary") or {}
    m = data.get("model") or {}
    bt = data.get("backtest") or {}
    files = data.get("files") or []
    trust = s.get("trust") or {}

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="ChangeRadar report: %s/%s" % (a["owner"], a["name"]),
                            author="ChangeRadar")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=24, leading=28, alignment=0,
                        textColor=colors.HexColor("#111827"))
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#111827"),
                        spaceBefore=10)
    P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=13)
    SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5,
                           textColor=colors.HexColor("#4b5563"))
    MONO = ParagraphStyle("M", parent=P, fontName="Courier", fontSize=7.5, leading=9.5)
    W = A4[0] - 36 * mm
    story = []

    def table(rows, widths, header=True, zebra=True):
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#9ca3af")),
              ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
        if header:
            st.append(("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8))
        if zebra:
            for i in range(1, len(rows)):
                if i % 2 == 0:
                    st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f9fafb")))
        t.setStyle(TableStyle(st))
        return t

    # -- cover -------------------------------------------------------------------------
    story += [Paragraph("ChangeRadar", ParagraphStyle("brand", parent=P, textColor=INDIGO,
                                                      fontName="Helvetica-Bold", fontSize=11)),
              Spacer(1, 4),
              Paragraph(escape("%s/%s" % (a["owner"], a["name"])), H1),
              Paragraph("Which files will need the most changes in the next %d months?"
                        % a["window_months"], P), Spacer(1, 6)]
    facts = [["Repository", a["url"]],
             ["Commit", (a.get("commit_sha") or "")[:12]],
             ["Snapshot (today)", (a.get("as_of") or "")[:10]],
             ["Mode", "Full (thesis method: screening + robust GA + Optuna)"
              if a["mode"] == "full" else "Quick (screening, default hyperparameters)"],
             ["Generated", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")],
             ["Pipeline", "v%s · seed %s" % (a["pipeline_version"], a["settings"].get("seed", 42))]]
    story.append(table(facts, [38 * mm, W - 38 * mm], header=False, zebra=False))
    story.append(Spacer(1, 10))
    kpis = [["Files analysed", "Top 20% of files hold", "Riskiest folder", "Trust grade"],
            ["{:,}".format(s.get("n_files", 0)), _pct(s.get("top20_share")) + " of predicted change",
             escape(s.get("riskiest_folder") or "–"),
             "%s (%s)" % (trust.get("grade", "–"), trust.get("label", ""))]]
    kt = Table(kpis, colWidths=[W / 4] * 4)
    kt.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica", 8),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#6b7280")),
                            ("FONT", (0, 1), (-1, 1), "Helvetica-Bold", 11),
                            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [kt, Spacer(1, 6), Paragraph(escape(trust.get("explanation", "")), SMALL)]

    story.append(Paragraph("Insights", H2))
    for ins in s.get("insights", []):
        story.append(Paragraph("• " + escape(ins["text"]).replace("`", ""), P))

    story.append(Paragraph("Top files", H2))
    rows = [["#", "File", "≈ commits", "Band", "Last yr", "Main driver"]]
    for f in files[:25]:
        rows.append([f["rank"], Paragraph(escape(f["path"]), MONO), "%.1f" % f["predicted"],
                     BAND_LABEL[f["band"]], "%d" % f["actual_last_year"],
                     escape(f.get("driver_label") or "–")])
    t = table(rows, [8 * mm, W - 98 * mm, 18 * mm, 18 * mm, 14 * mm, 40 * mm])
    style = []
    for i, f in enumerate(files[:25], start=1):
        style.append(("BACKGROUND", (3, i), (3, i), colors.HexColor(BAND_COLOR[f["band"]])))
        if f["band"] in ("critical", "high"):
            style.append(("TEXTCOLOR", (3, i), (3, i), colors.white))
    t.setStyle(TableStyle(style))
    story.append(t)

    # -- treemap --------------------------------------------------------------------------
    if tree:
        story += [PageBreak(), Paragraph("Map of the repository", H2),
                  Paragraph("Each box is a folder (bold outline) divided into its sub-folders and "
                            "files. Area is lines of code; colour is the predicted-risk percentile.",
                            SMALL), Spacer(1, 6),
                  treemap_drawing(tree, W, W * 0.72), Spacer(1, 4), legend_drawing(W)]
        bf = (data.get("overview") or {}).get("by_folder", [])[:10]
        if bf:
            story.append(Paragraph("Predicted change by folder", H2))
            rows = [["Folder", "Files", "≈ commits", "Share"]]
            rows += [[escape(r["name"]), r["n_files"], "%.0f" % r["predicted"], _pct(r["share"])]
                     for r in bf]
            story.append(table(rows, [W - 70 * mm, 20 * mm, 25 * mm, 25 * mm]))

    # -- model card --------------------------------------------------------------------------
    story += [PageBreak(), Paragraph("Model card", H2)]
    sel = m.get("selected_features", [])
    story.append(Paragraph("Selected features: <b>%d of %d</b> (after the |r| &gt; 0.95 filter)."
                           % (len(sel), m.get("n_available", 19)), P))
    rows = [["Feature", "Category", "Selected", "Mean |SHAP|"]]
    imp = {i["feature"]: i for i in m.get("importance", [])}
    for fi in m.get("features", []):
        if not fi.get("available"):
            continue
        rows.append([fi["label"], CATEGORY_NAMES[fi["category"]], "yes" if fi["selected"] else "",
                     _f(imp[fi["name"]]["mean_abs_phi"], 3) if fi["name"] in imp else ""])
    story.append(table(rows, [60 * mm, 35 * mm, 25 * mm, 30 * mm]))
    hp = m.get("hyperparams") or {}
    story.append(Spacer(1, 6))
    story.append(Paragraph("Hyperparameters (%s): %s" % (
        "Optuna" if m.get("hyperparams_source") == "optuna" else "defaults",
        escape(", ".join("%s=%s" % (k, v) for k, v in hp.items()))), SMALL))
    cv = m.get("cv") or {}
    if cv.get("arms"):
        story.append(Paragraph("Accuracy on this repository (%d-fold CV)" % cv.get("n_folds", 5), H2))
        rows = [["Model", "R² (fold mean)", "Spearman", "Top-20% capture"]]
        rows += [[x["label"], _f(x.get("r2")), _f(x.get("spearman")), _pct(x.get("capture20"))]
                 for x in cv["arms"]]
        story.append(table(rows, [60 * mm, 30 * mm, 30 * mm, 35 * mm]))
        story.append(Paragraph(escape(cv.get("protocol", "")), SMALL))
    tr = m.get("training") or {}
    story.append(Paragraph("Training facts", H2))
    rows = [["Training rows", "{:,}".format(tr.get("n_train_rows", 0)),
             "Changed in label window", "{:,}".format(tr.get("n_changed_rows", 0))],
            ["Training snapshot", (tr.get("train_snapshot") or "")[:10],
             "Label window", " – ".join(x[:10] for x in tr.get("label_window", []))],
            ["Ensemble", "%s networks" % tr.get("n_seeds", ""), "Seed", str(tr.get("seed", ""))]]
    story.append(table(rows, [35 * mm, 45 * mm, 40 * mm, W - 120 * mm], header=False))

    # -- backtest ----------------------------------------------------------------------------
    story += [PageBreak(), Paragraph("Backtest: if you had run this a year earlier", H2)]
    if bt.get("available"):
        story.append(Paragraph(escape(bt.get("headline", "")), P))
        mt = bt["metrics"]
        rows = [["", "R²", "Spearman", "Top-20% capture"],
                ["ChangeRadar", _f(mt["model"].get("r2")), _f(mt["model"].get("spearman")),
                 _pct(mt["model"].get("capture20"))],
                ["Last year's commits", _f(mt["persistence"].get("r2")),
                 _f(mt["persistence"].get("spearman")), _pct(mt["persistence"].get("capture20"))],
                ["Random order", "", "", "20%"]]
        story += [Spacer(1, 4), table(rows, [55 * mm, 30 * mm, 30 * mm, 35 * mm]), Spacer(1, 8),
                  KeepTogether([Paragraph("Capture curve", H2), lift_drawing(bt["lift"], W, 200)])]
        misses = (bt.get("misses") or {}).get("under", [])[:8]
        if misses:
            story.append(Paragraph("Biggest under-predictions", H2))
            rows = [["File", "Predicted", "Actual", "Driver"]]
            rows += [[Paragraph(escape(x["path"]), MONO), "%.1f" % x["predicted"],
                      "%d" % x["actual"], escape(x.get("driver") or "–")] for x in misses]
            story.append(table(rows, [W - 80 * mm, 20 * mm, 18 * mm, 42 * mm]))
    else:
        story.append(Paragraph(escape(bt.get("reason") or "No backtest was run."), P))

    story.append(Paragraph("Limitations", H2))
    for lim in m.get("limitations", []):
        story.append(Paragraph("• " + escape(lim), P))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#9ca3af"))
        canvas.drawString(18 * mm, 9 * mm, "ChangeRadar · %s/%s · %s" %
                          (a["owner"], a["name"], (a.get("commit_sha") or "")[:10]))
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, "page %d" % doc_.page)
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def badge_svg(label: str, text: str) -> str:
    lw = 8 + 6.5 * len(label)
    tw = 10 + 6.1 * len(text)
    w = lw + tw
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="20" role="img" '
            'aria-label="%s: %s"><title>%s: %s</title>'
            '<rect width="%d" height="20" rx="3" fill="#374151"/>'
            '<rect x="%d" width="%d" height="20" rx="3" fill="#4f46e5"/>'
            '<rect x="%d" width="4" height="20" fill="#4f46e5"/>'
            '<g fill="#fff" font-family="Verdana,Geneva,sans-serif" font-size="11">'
            '<text x="%d" y="14">%s</text><text x="%d" y="14">%s</text></g></svg>'
            % (w, escape(label), escape(text), escape(label), escape(text), w, lw, tw, lw,
               5, escape(label), lw + 5, escape(text)))
