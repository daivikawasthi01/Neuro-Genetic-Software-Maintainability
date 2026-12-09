import { FileCode2, FolderTree, Lightbulb, PieChart, TrendingUp } from "lucide-react";
import { useMemo } from "react";
import { useNavigate } from "react-router";
import { useOverview } from "@/api/hooks";
import type { Overview } from "@/api/types";
import { axisStyle, baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { BandBadge, BarList, ErrorState, Kpi, RichText, TrendMark, TrustBadge } from "@/components/domain";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { approx, int, pct, topPct } from "@/lib/format";
import { BAND_INFO, BANDS, riskColor } from "@/lib/risk";
import { useAnalysisCtx, useOpenFile } from "./context";

export default function OverviewTab() {
  const { analysis } = useAnalysisCtx();
  const q = useOverview(analysis.id);
  if (q.isLoading) return <OverviewSkeleton />;
  if (q.error || !q.data) return <ErrorState error={q.error} onRetry={() => q.refetch()} />;
  return <OverviewBody ov={q.data} id={analysis.id} windowMonths={analysis.window_months} />;
}

function OverviewSkeleton() {
  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Skeleton key={i} className="h-24" />
        ))}
      </div>
      <div className="grid gap-5 lg:grid-cols-2">
        <Skeleton className="h-80" />
        <Skeleton className="h-80" />
      </div>
    </div>
  );
}

function OverviewBody({ ov, id, windowMonths }: { ov: Overview; id: string; windowMonths: number }) {
  const s = ov.summary;
  const openFile = useOpenFile();
  const nav = useNavigate();
  const c = useChartColors();

  const histOption = useMemo(
    () => ({
      grid: { left: 44, right: 12, top: 12, bottom: 40 },
      tooltip: {
        ...baseTooltip(c),
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (ps: { dataIndex: number }[]) => {
          const b = ov.distribution[ps[0].dataIndex];
          return `${b.lo.toFixed(1)}–${b.hi.toFixed(1)} predicted commits<br/><b>${b.count}</b> files`;
        },
      },
      xAxis: {
        type: "category",
        data: ov.distribution.map((b) => b.lo.toFixed(b.hi < 10 ? 1 : 0)),
        name: `predicted commits in the next ${windowMonths} months`,
        nameLocation: "middle",
        nameGap: 26,
        ...axisStyle(c),
        splitLine: { show: false },
      },
      yAxis: { type: "value", name: "files", ...axisStyle(c) },
      series: [
        {
          type: "bar",
          barCategoryGap: "12%",
          data: ov.distribution.map((b, i) => ({
            value: b.count,
            itemStyle: { color: riskColor(30 + (70 * i) / Math.max(1, ov.distribution.length - 1)), borderRadius: [2, 2, 0, 0] },
          })),
        },
      ],
    }),
    [ov.distribution, c, windowMonths],
  );

  const total = s.n_files || 1;

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi icon={<FileCode2 />} label="Files analysed" value={int(s.n_files)}
          hint={`${int(s.n_train_rows)} training rows · ${s.n_selected} of ${s.n_available} features used`} />
        <Kpi icon={<PieChart />} label="Change held by the top 20% of files" value={pct(s.top20_share)}
          hint="share of all predicted commits" />
        <Kpi icon={<FolderTree />} label="Riskiest folder"
          value={<span className="font-mono text-lg" title={s.riskiest_folder ?? ""}>{s.riskiest_folder ?? "–"}</span>}
          hint={s.riskiest_folder_share != null ? `${pct(s.riskiest_folder_share)} of predicted change` : undefined} />
        <div className="rounded-xl border bg-card p-4 shadow-xs">
          <div className="text-xs font-medium text-muted-foreground">Model trust</div>
          <div className="mt-2">
            <TrustBadge trust={s.trust} size="lg" />
          </div>
          <div className="mt-2 text-xs text-muted-foreground">
            {s.trust.source === "backtest" ? "From the out-of-time backtest" : "From cross-validation (no backtest)"} ·
            top-20% capture {pct(s.trust.capture20)} vs {pct(s.trust.persistence_capture20)} for last year's counts
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" aria-label="Files per risk band">
        {BANDS.map((b) => (
          <button key={b} type="button" onClick={() => nav(`/a/${id}/files?band=${b}`)}
            className="inline-flex items-center gap-1.5 rounded-md border bg-card px-2 py-1 hover:border-primary/50 focus-visible:outline-2 focus-visible:outline-ring cursor-pointer">
            <BandBadge band={b} />
            <span className="tabular">{int(ov.band_counts[b] ?? 0)} files</span>
            <span className="hidden sm:inline">({BAND_INFO[b].range})</span>
          </button>
        ))}
      </div>

      <div className="grid gap-5 lg:grid-cols-[1.15fr_1fr]">
        <Card>
          <CardHeader title="Top 10 riskiest files" description="Click a file to see why." />
          <CardContent className="px-2">
            <ol>
              {ov.top_files.map((f) => (
                <li key={f.path}>
                  <button type="button" onClick={() => openFile(f.path)}
                    className="grid w-full grid-cols-[1.75rem_1fr_auto] items-center gap-2 rounded-lg px-3 py-2 text-left hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring cursor-pointer">
                    <span className="text-xs text-muted-foreground tabular">#{f.rank}</span>
                    <span className="min-w-0">
                      <span className="block truncate font-mono text-sm" title={f.path}>{f.path}</span>
                      <span className="text-xs text-muted-foreground">
                        {f.driver_label ? <>driver: {f.driver_label} {(f.driver_effect ?? 0) >= 0 ? "↑" : "↓"} · </> : null}
                        last year {int(f.actual_last_year)} · <TrendMark trend={f.trend} />
                      </span>
                    </span>
                    <span className="flex flex-col items-end gap-1">
                      <span className="text-sm font-semibold tabular">{approx(f.predicted)}</span>
                      <BandBadge band={f.band} />
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </CardContent>
        </Card>

        <div className="space-y-5">
          <Card>
            <CardHeader title="Distribution of predicted change"
              description="Most files are predicted to change little; a long tail carries most of the work." />
            <CardContent>
              <Chart option={histOption} height={220} label="Histogram of predicted commits per file"
                description={ov.distribution.map((b) => `${b.lo.toFixed(1)} to ${b.hi.toFixed(1)}: ${b.count} files`).join("; ")} />
            </CardContent>
          </Card>
          <Card>
            <CardHeader title={<span className="inline-flex items-center gap-2"><Lightbulb className="size-4 text-warning" aria-hidden /> Insights</span>}
              description="Generated from templates over the predictions; no language model." />
            <CardContent>
              <ul className="space-y-2 text-sm">
                {s.insights.map((ins, i) => (
                  <li key={i} className="flex gap-2">
                    <TrendingUp className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden />
                    <span><RichText text={ins.text} /></span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader title="Predicted change by folder" description="Share of all predicted commits; click to filter the file table." />
          <CardContent>
            <BarList
              rows={ov.by_folder.map((r) => ({
                name: r.name,
                value: r.share,
                label: (
                  <Tooltip content={`${int(r.n_files)} files · ${approx(r.predicted)} commits`}>
                    <span tabIndex={-1}>{r.name}/ <span className="text-muted-foreground">({int(r.n_files)})</span></span>
                  </Tooltip>
                ),
              }))}
              onSelect={(name) => nav(`/a/${id}/files?folder=${encodeURIComponent(name)}`)}
            />
          </CardContent>
        </Card>
        <Card>
          <CardHeader title="Predicted change by language" />
          <CardContent>
            <BarList rows={ov.by_language.map((r) => ({ name: r.name, value: r.share,
              label: <span className="font-sans">{r.name} <span className="text-muted-foreground">({int(r.n_files)} files, {pct(r.n_files / total)} of files)</span></span> }))}
              color="var(--cat-a)" />
            <p className="mt-4 text-xs text-muted-foreground">
              Top file: {ov.top_files[0] ? `${ov.top_files[0].path} (${topPct(ov.top_files[0].top_pct)})` : "–"}.
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
