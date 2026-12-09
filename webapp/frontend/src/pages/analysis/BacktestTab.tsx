import { CalendarRange, TimerReset } from "lucide-react";
import { useMemo } from "react";
import { useBacktest } from "@/api/hooks";
import type { Backtest, Miss, Scores } from "@/api/types";
import { axisStyle, baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { EmptyState, ErrorState, RichText } from "@/components/domain";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Table, Td, Th, Tr } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { approx, date, int, num, pct } from "@/lib/format";
import { cn } from "@/lib/utils";
import { useAnalysisCtx } from "./context";

export default function BacktestTab() {
  const { analysis } = useAnalysisCtx();
  const q = useBacktest(analysis.id);
  if (q.isLoading) {
    return (
      <div className="space-y-5">
        <Skeleton className="h-24" />
        <div className="grid gap-5 lg:grid-cols-2">
          <Skeleton className="h-80" />
          <Skeleton className="h-80" />
        </div>
      </div>
    );
  }
  if (q.error || !q.data) return <ErrorState error={q.error} onRetry={() => q.refetch()} />;
  const b = q.data;
  if (!b.available) {
    return (
      <EmptyState title="No backtest for this analysis" icon={<TimerReset />}>
        {b.reason ?? "The repository is too young for an out-of-time test."} A backtest needs about two windows of history:
        the model is trained on the older one and scored on what really happened in the newer one. The trust grade falls back to
        cross-validation.
      </EmptyState>
    );
  }
  return <BacktestBody b={b} />;
}

function BacktestBody({ b }: { b: Backtest }) {
  const c = useChartColors();
  const m = b.metrics;

  const liftOption = useMemo(
    () => ({
      grid: { left: 48, right: 16, top: 34, bottom: 42 },
      legend: { top: 0, textStyle: { color: c.muted, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
      tooltip: {
        ...baseTooltip(c),
        trigger: "axis",
        valueFormatter: (v: number | null) => (v == null ? "–" : pct(v)),
      },
      xAxis: {
        type: "value", min: 0, max: 1, name: "share of files reviewed, riskiest first", nameLocation: "middle", nameGap: 26,
        ...axisStyle(c), axisLabel: { ...axisStyle(c).axisLabel, formatter: (v: number) => pct(v) },
      },
      yAxis: {
        type: "value", min: 0, max: 1, name: "share of real change found",
        ...axisStyle(c), axisLabel: { ...axisStyle(c).axisLabel, formatter: (v: number) => pct(v) },
      },
      series: [
        { name: "ChangeRadar", type: "line", showSymbol: false, data: b.lift.map((p) => [p.x, p.model ?? null]), lineStyle: { width: 2.5, color: c.primary }, itemStyle: { color: c.primary },
          markLine: { silent: true, symbol: "none", label: { color: c.muted, formatter: "top 20%" }, lineStyle: { color: c.axis, type: "dotted" }, data: [{ xAxis: 0.2 }] } },
        { name: "Last year's counts", type: "line", showSymbol: false, data: b.lift.map((p) => [p.x, p.persistence ?? null]), lineStyle: { width: 2, type: "dashed", color: c.persistence }, itemStyle: { color: c.persistence } },
        { name: "Perfect", type: "line", showSymbol: false, data: b.lift.map((p) => [p.x, p.perfect ?? null]), lineStyle: { width: 1, color: c.perfect }, itemStyle: { color: c.perfect } },
        { name: "Random", type: "line", showSymbol: false, data: b.lift.map((p) => [p.x, p.random]), lineStyle: { width: 1, type: "dotted", color: c.random }, itemStyle: { color: c.random } },
      ],
    }),
    [b.lift, c],
  );

  const scatterOption = useMemo(() => {
    const t = (v: number) => Math.log1p(Math.max(0, v));
    const max = Math.max(1, ...b.scatter.map((p) => Math.max(p.actual, p.predicted)));
    const ticks = [0, 1, 3, 10, 30, 100, 300, 1000, 3000].filter((v) => v <= max * 1.2);
    const fmtAxis = (v: number) => {
      const raw = Math.expm1(v);
      const near = ticks.find((tk) => Math.abs(t(tk) - v) < 0.02);
      return near != null ? String(near) : raw < 10 ? raw.toFixed(0) : String(Math.round(raw));
    };
    return {
      grid: { left: 48, right: 16, top: 16, bottom: 42 },
      tooltip: {
        ...baseTooltip(c),
        trigger: "item",
        formatter: (p: { data: [number, number, string, number, number] }) =>
          `<div style="font-family:'JetBrains Mono',monospace;max-width:300px;word-break:break-all">${p.data[2].replace(/[&<>]/g, "")}</div>` +
          `Predicted ${approx(p.data[4])} · actual ${int(p.data[3])}`,
      },
      xAxis: { type: "value", name: "predicted commits", nameLocation: "middle", nameGap: 26, max: t(max * 1.1), ...axisStyle(c), axisLabel: { ...axisStyle(c).axisLabel, formatter: fmtAxis } },
      yAxis: { type: "value", name: "actual commits", max: t(max * 1.1), ...axisStyle(c), axisLabel: { ...axisStyle(c).axisLabel, formatter: fmtAxis } },
      series: [
        {
          type: "scatter",
          symbolSize: 5,
          large: b.scatter.length > 2000,
          itemStyle: { color: c.primary, opacity: 0.45 },
          data: b.scatter.map((p) => [t(p.predicted), t(p.actual), p.path, p.actual, p.predicted]),
          markLine: { silent: true, symbol: "none", lineStyle: { color: c.axis, type: "dashed" }, label: { show: false },
            data: [[{ coord: [0, 0] }, { coord: [t(max * 1.1), t(max * 1.1)] }]] },
        },
      ],
    };
  }, [b.scatter, c]);

  return (
    <div className="space-y-5">
      <Card>
        <CardContent className="pt-5">
          <div className="flex flex-wrap items-start gap-4">
            <CalendarRange className="mt-0.5 size-5 shrink-0 text-primary" aria-hidden />
            <div className="min-w-0 flex-1 space-y-1">
              {b.headline && <p className="text-base font-medium"><RichText text={b.headline} /></p>}
              <p className="text-sm text-muted-foreground">
                Trained on the repository as it was on <b className="text-foreground">{date(b.train_snapshot)}</b>, then asked to predict
                files as of <b className="text-foreground">{date(b.score_snapshot)}</b>
                {b.truth_window?.length === 2 && <> and compared with the real commits between {date(b.truth_window[0])} and {date(b.truth_window[1])}</>}.
                {" "}{int(b.n_train_rows)} training rows, {int(b.n_rows)} files scored. The model never saw that future.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {m && <ScoreTable model={m.model} persistence={m.persistence} random20={m.random_capture20} />}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader title="How much real change you would catch" description="Review files in the predicted order; how much of what really changed have you found?" />
          <CardContent>
            <Chart option={liftOption} height={300} label="Lift curve: share of real change captured against share of files reviewed"
              description={m ? `Reviewing the top 20% of files finds ${pct(m.model.capture20)} of real change with ChangeRadar, ${pct(m.persistence.capture20)} with last year's counts and ${pct(m.random_capture20)} at random.` : undefined} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader title="Predicted vs actual" description="One dot per file (log scale). Dots on the dashed line were predicted exactly." />
          <CardContent>
            {b.scatter.length ? (
              <Chart option={scatterOption} height={300} label="Scatter plot of predicted against actual commits per file"
                description={`${b.scatter.length} files. Spearman rank correlation ${num(m?.model.spearman)}.`} />
            ) : (
              <p className="text-sm text-muted-foreground">No per-file points were stored.</p>
            )}
          </CardContent>
        </Card>
      </div>

      {b.misses && (
        <div className="grid gap-5 lg:grid-cols-2">
          <MissTable title="Biggest surprises: busier than predicted" rows={b.misses.under} />
          <MissTable title="Quieter than predicted" rows={b.misses.over} />
        </div>
      )}
    </div>
  );
}

function ScoreTable({ model, persistence, random20 }: { model: Scores; persistence: Scores; random20: number }) {
  const rows: { key: string; label: string; hint: string; fmt: (v: number | null | undefined) => string; m: number | null | undefined; p: number | null | undefined; r?: number }[] = [
    { key: "capture20", label: "Top-20% capture", hint: "share of real commits that land in the predicted top 20% of files", fmt: (v) => pct(v), m: model.capture20, p: persistence.capture20, r: random20 },
    { key: "spearman", label: "Spearman ρ", hint: "does the ranking match the real ranking? 1 = perfectly", fmt: (v) => num(v), m: model.spearman, p: persistence.spearman, r: 0 },
    { key: "r2", label: "R²", hint: "share of variance in commit counts explained; can be negative", fmt: (v) => num(v), m: model.r2, p: persistence.r2 },
  ];
  return (
    <Card>
      <CardHeader title="Scores on the held-out future" description="ChangeRadar against the simplest honest baseline: expect each file to change as much as it did last year." />
      <CardContent>
        <Table>
          <thead>
            <Tr>
              <Th>Metric</Th>
              <Th className="text-right">ChangeRadar</Th>
              <Th className="text-right">Last year's counts</Th>
              <Th className="text-right">Random</Th>
            </Tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const better = r.m != null && r.p != null && r.m > r.p;
              return (
                <Tr key={r.key}>
                  <Td>
                    <div className="font-medium">{r.label}</div>
                    <div className="text-xs text-muted-foreground">{r.hint}</div>
                  </Td>
                  <Td className={cn("text-right text-base font-semibold", better && "text-success")}>
                    {r.fmt(r.m)}
                    {better && <span className="sr-only"> (better than last year's counts)</span>}
                  </Td>
                  <Td className="text-right text-muted-foreground">{r.fmt(r.p)}</Td>
                  <Td className="text-right text-muted-foreground">{r.r != null ? r.fmt(r.r) : "–"}</Td>
                </Tr>
              );
            })}
          </tbody>
        </Table>
      </CardContent>
    </Card>
  );
}

function MissTable({ title, rows }: { title: string; rows: Miss[] }) {
  return (
    <Card>
      <CardHeader title={title} />
      <CardContent className="px-2">
        {rows.length ? (
          <Table>
            <thead>
              <Tr>
                <Th>File</Th>
                <Th className="text-right">Predicted</Th>
                <Th className="text-right">Actual</Th>
                <Th className="text-right">Year before</Th>
              </Tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <Tr key={r.path}>
                  <Td className="max-w-64"><span className="block truncate font-mono text-xs" title={r.path}>{r.path}</span>
                    {r.driver && <span className="text-[11px] text-muted-foreground">driver: {r.driver}</span>}</Td>
                  <Td className="text-right">{approx(r.predicted)}</Td>
                  <Td className="text-right font-medium">{int(r.actual)}</Td>
                  <Td className="text-right text-muted-foreground">{int(r.last_year)}</Td>
                </Tr>
              ))}
            </tbody>
          </Table>
        ) : (
          <p className="px-3 text-sm text-muted-foreground">None.</p>
        )}
      </CardContent>
    </Card>
  );
}
