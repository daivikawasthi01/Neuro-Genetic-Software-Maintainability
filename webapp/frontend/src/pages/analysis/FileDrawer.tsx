import { Check, Copy, ExternalLink, GitCommitHorizontal, Users } from "lucide-react";
import { useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { useFileDetail } from "@/api/hooks";
import type { AnalysisOut, FileDetail, MetricRow, ShapItem } from "@/api/types";
import { useChartColors } from "@/components/charts/Chart";
import {
  BandBadge,
  CategoryDot,
  CategoryLegend,
  DistributionBar,
  ErrorState,
  Sparkline,
  TrendMark,
} from "@/components/domain";
import { Button } from "@/components/ui/button";
import { Sheet } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/misc";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/api/client";
import { CATEGORIES } from "@/lib/categories";
import { approx, featureValue, int, signed, topPct } from "@/lib/format";
import { cn } from "@/lib/utils";

/** The per-file panel. Opened by ?file=<path>, so every file has a shareable link. */
export function FileDrawer({ analysis }: { analysis: AnalysisOut }) {
  const [sp, setSp] = useSearchParams();
  const path = sp.get("file");
  const q = useFileDetail(analysis.id, path);

  const close = () =>
    setSp((prev) => {
      const next = new URLSearchParams(prev);
      next.delete("file");
      return next;
    });
  const openOther = (p: string) =>
    setSp((prev) => {
      const next = new URLSearchParams(prev);
      next.set("file", p);
      return next;
    });

  const d = q.data;
  return (
    <Sheet
      open={!!path}
      onOpenChange={(o) => !o && close()}
      title={<span className="font-mono">{path}</span>}
      description={d ? `${d.language} · ${int(d.loc)} lines · folder ${d.folder || "(root)"}` : "Loading file details"}
    >
      {q.isLoading ? (
        <DrawerSkeleton />
      ) : q.error || !d ? (
        <div className="p-5">
          <ErrorState
            title={q.error instanceof ApiError && q.error.status === 404 ? "This file is not in the analysis" : "Could not load this file"}
            error={q.error}
            onRetry={() => q.refetch()}
          />
        </div>
      ) : (
        <DrawerBody d={d} windowMonths={analysis.window_months} onOpen={openOther} />
      )}
    </Sheet>
  );
}

function DrawerSkeleton() {
  return (
    <div className="space-y-4 p-5" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-20" />
      <Skeleton className="h-64" />
      <Skeleton className="h-40" />
    </div>
  );
}

function DrawerBody({ d, windowMonths, onOpen }: { d: FileDetail; windowMonths: number; onOpen: (p: string) => void }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(d.path);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard can be blocked; nothing to do */
    }
  };
  const lastYear = d.history.reduce((a, b) => a + b, 0);

  return (
    <div className="space-y-6 p-5">
      {/* headline */}
      <section aria-label="Prediction" className="rounded-xl border bg-card p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="text-3xl font-semibold tracking-tight tabular">{approx(d.predicted)}</div>
            <div className="text-sm text-muted-foreground">commits predicted in the next {windowMonths} months</div>
          </div>
          <div className="flex flex-col items-end gap-1.5">
            <BandBadge band={d.band} />
            <span className="text-xs text-muted-foreground tabular">
              rank #{int(d.rank)} · {topPct(d.top_pct)}
            </span>
          </div>
        </div>
        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-sm sm:grid-cols-4">
          <div>
            <dt className="text-xs text-muted-foreground">Last 12 months</dt>
            <dd className="font-medium tabular">{int(d.actual_last_year)} commits</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Trend</dt>
            <dd><TrendMark trend={d.trend} /></dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Authors (12 m)</dt>
            <dd className="font-medium tabular">{int(d.authors_12m)}</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Biggest driver</dt>
            <dd className="truncate font-medium" title={d.driver_label ?? ""}>
              {d.driver_label ? `${d.driver_label} ${(d.driver_effect ?? 0) >= 0 ? "↑" : "↓"}` : "–"}
            </dd>
          </div>
        </dl>
        <div className="mt-4 flex flex-wrap gap-2">
          <Button asChild size="sm" variant="outline">
            <a href={d.github_url} target="_blank" rel="noreferrer">
              <ExternalLink /> Open on GitHub
            </a>
          </Button>
          <Button size="sm" variant="ghost" onClick={copy}>
            {copied ? <Check /> : <Copy />} {copied ? "Copied" : "Copy path"}
          </Button>
        </div>
      </section>

      {/* why */}
      <section aria-labelledby="why-h">
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h3 id="why-h" className="text-sm font-semibold">Why this prediction</h3>
          {d.shap && (
            <span className="text-xs text-muted-foreground">
              Shapley values · {d.shap.method === "exact" ? "exact" : "sampled"}
            </span>
          )}
        </div>
        {d.shap && d.shap.items.length ? (
          <>
            <Waterfall base={d.shap.base} prediction={d.shap.prediction} items={d.shap.items} />
            <p className="mt-2 text-xs text-muted-foreground">
              Starts from a typical file (every feature at the repository median) and adds each feature's push.
              Orange pushes the prediction up, blue pulls it down. These are the model's reasons, not proof of cause.
            </p>
          </>
        ) : (
          <p className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
            No explanation is stored for this file (explanations are computed for the top-ranked files).
          </p>
        )}
      </section>

      {/* history */}
      <section aria-labelledby="hist-h">
        <div className="mb-2 flex items-baseline justify-between gap-2">
          <h3 id="hist-h" className="text-sm font-semibold">Commit history</h3>
          <span className="inline-flex items-center gap-3 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1"><GitCommitHorizontal className="size-3.5" aria-hidden />{int(lastYear)} in {d.history.length} months</span>
            <span className="inline-flex items-center gap-1"><Users className="size-3.5" aria-hidden />{int(d.authors_12m)} authors</span>
          </span>
        </div>
        {d.history.length ? (
          <Sparkline values={d.history} labels={d.history_months} height={48} />
        ) : (
          <p className="text-sm text-muted-foreground">No commit history available.</p>
        )}
      </section>

      <MetricsTable metrics={d.metrics} />

      {/* similar */}
      <section aria-labelledby="sim-h">
        <h3 id="sim-h" className="mb-2 text-sm font-semibold">Similar files</h3>
        {d.similar.length ? (
          <ul className="divide-y rounded-lg border">
            {d.similar.map((s) => (
              <li key={s.path}>
                <button
                  type="button"
                  onClick={() => onOpen(s.path)}
                  className="flex w-full items-center gap-3 px-3 py-2 text-left hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring cursor-pointer"
                >
                  <span className="min-w-0 flex-1 truncate font-mono text-xs" title={s.path}>{s.path}</span>
                  <span className="text-xs tabular text-muted-foreground">{approx(s.predicted)}</span>
                  <BandBadge band={s.band} compact />
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-muted-foreground">No similar files found.</p>
        )}
        <p className="mt-1.5 text-xs text-muted-foreground">Nearest neighbours on the standardised metrics.</p>
      </section>
    </div>
  );
}

/** SHAP waterfall drawn in HTML: base → each feature's push → this file's prediction. */
export function Waterfall({ base, prediction, items, maxItems = 10 }: { base: number; prediction: number; items: ShapItem[]; maxItems?: number }) {
  const c = useChartColors();
  const rows = useMemo(() => {
    const sorted = [...items].sort((a, b) => Math.abs(b.phi) - Math.abs(a.phi));
    const head = sorted.slice(0, maxItems);
    const tail = sorted.slice(maxItems);
    type Row = { key: string; label: string; category?: string; detail?: string; start: number; end: number; kind: "base" | "pos" | "neg" | "total" };
    const out: Row[] = [{ key: "__base", label: "Typical file", detail: "all features at the repo median", start: 0, end: base, kind: "base" }];
    let cum = base;
    for (const it of head) {
      out.push({
        key: it.feature,
        label: it.label,
        category: it.category,
        detail: `${featureValue(it.value)} here vs ${featureValue(it.baseline_value)} typical`,
        start: cum,
        end: cum + it.phi,
        kind: it.phi >= 0 ? "pos" : "neg",
      });
      cum += it.phi;
    }
    if (tail.length) {
      const phi = tail.reduce((a, t) => a + t.phi, 0);
      out.push({ key: "__rest", label: `${tail.length} other features`, start: cum, end: cum + phi, kind: phi >= 0 ? "pos" : "neg" });
      cum += phi;
    }
    out.push({ key: "__total", label: "This file", detail: "the model's prediction", start: 0, end: prediction, kind: "total" });
    return out;
  }, [items, base, prediction, maxItems]);

  const lo = Math.min(0, ...rows.map((r) => Math.min(r.start, r.end)));
  const hi = Math.max(1e-9, ...rows.map((r) => Math.max(r.start, r.end)));
  const span = hi - lo || 1;
  const x = (v: number) => ((v - lo) / span) * 100;
  const color = { base: c.random, pos: c.positive, neg: c.negative, total: c.primary };

  return (
    <div role="table" aria-label="Contribution of each feature to the prediction" className="space-y-1">
      {rows.map((r) => {
        const left = x(Math.min(r.start, r.end));
        const width = Math.max(0.6, Math.abs(x(r.end) - x(r.start)));
        const delta = r.end - r.start;
        return (
          <div role="row" key={r.key} className={cn("grid grid-cols-[minmax(0,11rem)_1fr_4rem] items-center gap-2", (r.kind === "base" || r.kind === "total") && "font-medium")}>
            <div role="rowheader" className="min-w-0 text-xs">
              <div className="flex items-center gap-1.5 truncate">
                {r.category && <CategoryDot category={r.category} />}
                <span className="truncate" title={r.label}>{r.label}</span>
              </div>
              {r.detail && <div className="truncate text-[10px] text-muted-foreground" title={r.detail}>{r.detail}</div>}
            </div>
            <div role="cell" className="relative h-5 rounded bg-muted/50">
              <div className="absolute top-0.5 bottom-0.5 rounded-sm" style={{ left: `${left}%`, width: `${width}%`, background: color[r.kind] }} />
            </div>
            <div role="cell" className="text-right text-xs tabular">
              {r.kind === "base" || r.kind === "total" ? approx(r.end) : signed(delta, Math.abs(delta) < 0.1 ? 2 : 1)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function MetricsTable({ metrics }: { metrics: MetricRow[] }) {
  const [onlySelected, setOnlySelected] = useState(false);
  const rows = useMemo(() => {
    const order = Object.fromEntries(CATEGORIES.map((c, i) => [c, i]));
    return [...metrics]
      .filter((m) => !onlySelected || m.selected)
      .sort((a, b) => order[a.category] - order[b.category] || a.label.localeCompare(b.label));
  }, [metrics, onlySelected]);
  const nSel = metrics.filter((m) => m.selected).length;

  return (
    <section aria-labelledby="metrics-h">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h3 id="metrics-h" className="text-sm font-semibold">All {metrics.length} metrics</h3>
        <label className="inline-flex items-center gap-2 text-xs text-muted-foreground">
          <Switch checked={onlySelected} onCheckedChange={setOnlySelected} aria-label="Only features the model uses" />
          Only the {nSel} the model uses
        </label>
      </div>
      <div className="mb-2"><CategoryLegend /></div>
      <div className="overflow-x-auto rounded-lg border scrollbar-thin">
        <table className="w-full text-xs tabular">
          <thead className="bg-muted/50 text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2 text-left font-medium">Metric</th>
              <th scope="col" className="px-3 py-2 text-right font-medium">This file</th>
              <th scope="col" className="px-3 py-2 text-right font-medium">Repo median</th>
              <th scope="col" className="px-3 py-2 text-left font-medium">Where it sits</th>
              <th scope="col" className="px-2 py-2 text-center font-medium"><span className="sr-only">Used by the model</span><Check className="mx-auto size-3.5" aria-hidden /></th>
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.feature} className={cn("border-t", !m.selected && "text-muted-foreground")}>
                <th scope="row" className="px-3 py-1.5 text-left font-normal">
                  <Tooltip content={<div><div className="font-semibold">{m.label}</div><p>{m.description}</p><p className="mt-1 text-muted-foreground">p10 {featureValue(m.p10)} · p90 {featureValue(m.p90)} · range {featureValue(m.min)}–{featureValue(m.max)}</p></div>}>
                    <span tabIndex={0} className="inline-flex items-center gap-1.5 cursor-help rounded focus-visible:outline-2 focus-visible:outline-ring">
                      <CategoryDot category={m.category} /> {m.label}
                    </span>
                  </Tooltip>
                </th>
                <td className="px-3 py-1.5 text-right font-medium text-foreground">{featureValue(m.value)}</td>
                <td className="px-3 py-1.5 text-right">{featureValue(m.median)}</td>
                <td className="px-3 py-1.5">
                  <div className="flex items-center gap-2">
                    <DistributionBar percentile={m.percentile} label={`${m.label}: higher than ${Math.round(m.percentile)}% of files`} />
                    <span className="w-9 text-[10px] text-muted-foreground">p{Math.round(m.percentile)}</span>
                  </div>
                </td>
                <td className="px-2 py-1.5 text-center">
                  {m.selected ? <Check className="mx-auto size-3.5 text-primary" aria-label="used by the model" /> : <span className="sr-only">not used</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-1.5 text-xs text-muted-foreground">
        The bar spans the repository's 10th–90th percentile; the tick is the median and the dot is this file.
      </p>
    </section>
  );
}
