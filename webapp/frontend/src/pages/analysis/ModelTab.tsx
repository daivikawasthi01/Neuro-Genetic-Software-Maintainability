import { AlertTriangle, Dna, Info, Layers, Settings2, Sigma } from "lucide-react";
import { useMemo } from "react";
import { useModelCard } from "@/api/hooks";
import type { ArmMetrics, GASummary, ModelCard } from "@/api/types";
import { axisStyle, baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { CategoryLegend, ErrorState, FeatureChip, Kpi, RichText, TrustBadge } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Alert, Collapsible, Table, Td, Th, Tr } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { CATEGORIES, CATEGORY_INFO, categoryColor } from "@/lib/categories";
import { int, num, pct } from "@/lib/format";
import { useAnalysisCtx } from "./context";

export default function ModelTab() {
  const { analysis } = useAnalysisCtx();
  const q = useModelCard(analysis.id);
  if (q.isLoading) {
    return (
      <div className="grid gap-5 lg:grid-cols-2">
        <Skeleton className="h-56" />
        <Skeleton className="h-56" />
        <Skeleton className="h-72 lg:col-span-2" />
      </div>
    );
  }
  if (q.error || !q.data) return <ErrorState error={q.error} onRetry={() => q.refetch()} />;
  return <ModelBody m={q.data} />;
}

function ModelBody({ m }: { m: ModelCard }) {
  const { analysis } = useAnalysisCtx();
  const c = useChartColors();
  const main = m.cv.arms[0] as ArmMetrics | undefined;

  const importanceRows = useMemo(() => [...m.importance].sort((a, b) => b.mean_abs_phi - a.mean_abs_phi), [m.importance]);

  const impOption = useMemo(
    () => ({
      grid: { left: 8, right: 48, top: 4, bottom: 4, containLabel: true },
      tooltip: {
        ...baseTooltip(c),
        trigger: "item",
        formatter: (p: { dataIndex: number }) => {
          const r = importanceRows[p.dataIndex];
          return `<b>${r.label}</b><br/>${CATEGORY_INFO[r.category].name} · mean |SHAP| ${num(r.mean_abs_phi, 3)}<br/>${pct(r.share, 1)} of the total`;
        },
      },
      xAxis: { type: "value", ...axisStyle(c), axisLabel: { show: false }, splitLine: { show: false } },
      yAxis: {
        type: "category",
        inverse: true,
        data: importanceRows.map((r) => r.label),
        ...axisStyle(c),
        axisLine: { show: false },
      },
      series: [
        {
          type: "bar",
          barMaxWidth: 16,
          data: importanceRows.map((r) => ({ value: r.share, itemStyle: { color: categoryColor(r.category, c.dark), borderRadius: [0, 3, 3, 0] } })),
          label: { show: true, position: "right", color: c.muted, fontSize: 11, formatter: (p: { value: number }) => pct(p.value, 0) },
        },
      ],
    }),
    [importanceRows, c],
  );

  const byCat = CATEGORIES.map((cat) => ({ cat, feats: m.features.filter((f) => f.category === cat) }));
  const hp = Object.entries(m.hyperparams ?? {});
  const training = Object.entries(m.training ?? {});

  return (
    <div className="space-y-5">
      {/* headline numbers */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border bg-card p-4 shadow-xs">
          <div className="text-xs font-medium text-muted-foreground">Trust</div>
          <div className="mt-2"><TrustBadge trust={m.trust} size="lg" /></div>
          <p className="mt-2 text-xs text-muted-foreground">{m.trust.explanation}</p>
        </div>
        <Kpi icon={<Layers />} label="Features used" value={`${m.n_selected} of ${m.n_available}`}
          hint={analysis.mode === "full" ? "chosen by the genetic algorithm" : "quick mode: all after the correlation filter"} />
        <Kpi icon={<Sigma />} label={`CV R² (${m.cv.n_folds} folds)`} value={num(main?.r2)}
          hint={main ? `Spearman ${num(main.spearman)} · top-20% capture ${pct(main.capture20)}` : undefined} />
        <Kpi icon={<Settings2 />} label="Hyperparameters" value={m.hyperparams_source === "optuna" ? "Tuned" : "Defaults"}
          hint={m.hyperparams_source === "optuna" ? "searched with Optuna" : "the thesis defaults"} />
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {/* features */}
        <Card>
          <CardHeader title="The 19 metrics" description="Filled chips are the features the model uses; dashed ones were available but left out." />
          <CardContent className="space-y-4">
            <CategoryLegend />
            {byCat.map(({ cat, feats }) => (
              <div key={cat}>
                <div className="mb-1.5 text-xs font-medium text-muted-foreground">
                  {cat} · {CATEGORY_INFO[cat].name} ({feats.filter((f) => f.selected).length}/{feats.length} used)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {feats.map((f) => (
                    <Tooltip
                      key={f.name}
                      content={
                        <div>
                          <div className="font-semibold">{f.label}</div>
                          <p>{f.description}</p>
                          <p className="mt-1 text-muted-foreground">
                            {f.selected ? "Used by the model." : f.available ? "Available, not selected." : "Not available (dropped as a near-duplicate or constant)."}
                            {f.screened && " Passed screening."}
                            {f.screen_score != null && ` Screen score ${num(f.screen_score, 3)}.`}
                          </p>
                        </div>
                      }
                    >
                      <span tabIndex={0} className="rounded-md focus-visible:outline-2 focus-visible:outline-ring">
                        <FeatureChip label={f.label} category={f.category} muted={!f.selected}
                          className={!f.available ? "line-through opacity-60" : undefined} title="" />
                      </span>
                    </Tooltip>
                  ))}
                </div>
              </div>
            ))}
            {m.dropped_correlated.length > 0 && (
              <div className="rounded-lg bg-muted/50 p-3 text-xs">
                <div className="mb-1 font-medium">Dropped as near-duplicates (|r| &gt; 0.95)</div>
                <ul className="space-y-0.5 text-muted-foreground">
                  {m.dropped_correlated.map((d) => (
                    <li key={d.feature}>
                      <code className="text-foreground">{d.feature}</code> ≈ {d.with.map((w) => <code key={w} className="mr-1">{w}</code>)} (r = {num(d.r)})
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </CardContent>
        </Card>

        {/* importance */}
        <Card>
          <CardHeader title="What the model relies on" description={`Mean absolute Shapley value per feature across files (${m.shap.method === "exact" ? "exact" : `sampled, ${m.shap.permutations} permutations`}).`} />
          <CardContent>
            {importanceRows.length ? (
              <Chart option={impOption} height={Math.max(160, importanceRows.length * 26)} label="Feature importance bar chart"
                description={importanceRows.map((r) => `${r.label}: ${pct(r.share, 0)}`).join("; ")} />
            ) : (
              <p className="text-sm text-muted-foreground">No importance values were stored.</p>
            )}
            <p className="mt-2 text-xs text-muted-foreground">
              A typical file (every feature at the repo median) is predicted ≈ {num(m.shap.baseline_prediction, 1)} commits.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* CV */}
      <Card>
        <CardHeader title="Cross-validation" description={<RichText text={m.cv.protocol} />} />
        <CardContent>
          <Table>
            <thead>
              <Tr>
                <Th>Model</Th>
                <Th className="text-right">R² (fold mean)</Th>
                <Th className="text-right">R² (pooled)</Th>
                <Th className="text-right">Spearman ρ</Th>
                <Th className="text-right">Top-20% capture</Th>
                <Th>Per fold R²</Th>
              </Tr>
            </thead>
            <tbody>
              {m.cv.arms.map((a, i) => (
                <Tr key={a.key} className={i === 0 ? "font-medium" : "text-muted-foreground"}>
                  <Td>{a.label}{i === 0 && <Badge variant="primary" className="ml-2">this model</Badge>}</Td>
                  <Td className="text-right">{num(a.r2)}</Td>
                  <Td className="text-right">{num(a.r2_pooled)}</Td>
                  <Td className="text-right">{num(a.spearman)}</Td>
                  <Td className="text-right">{pct(a.capture20)}</Td>
                  <Td><FoldDots values={a.fold_r2} /></Td>
                </Tr>
              ))}
            </tbody>
          </Table>
        </CardContent>
      </Card>

      {m.ga && <GACard ga={m.ga} />}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader title="Settings" />
          <CardContent className="space-y-4">
            <KeyValues title="Hyperparameters" rows={hp} />
            {training.length > 0 && <KeyValues title="Training" rows={training} />}
            {m.hyperparams_all && (
              <Collapsible title="All tuned values">
                <KeyValues rows={Object.entries(m.hyperparams_all)} />
              </Collapsible>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader title={<span className="inline-flex items-center gap-2"><AlertTriangle className="size-4 text-warning" aria-hidden /> Limitations</span>} />
          <CardContent>
            <ul className="list-disc space-y-1.5 pl-5 text-sm">
              {m.limitations.map((l, i) => (
                <li key={i}><RichText text={l} /></li>
              ))}
            </ul>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function FoldDots({ values }: { values: (number | null)[] }) {
  const ok = values.filter((v): v is number => v != null);
  if (!ok.length) return <span className="text-muted-foreground">–</span>;
  const lo = Math.min(0, ...ok);
  const hi = Math.max(1, ...ok);
  return (
    <div className="relative h-4 w-32" role="img" aria-label={`Fold R²: ${ok.map((v) => num(v)).join(", ")}`}>
      <div className="absolute inset-x-0 top-1/2 h-px bg-border" />
      {lo < 0 && <div className="absolute top-0 h-4 w-px bg-muted-foreground/40" style={{ left: `${((0 - lo) / (hi - lo)) * 100}%` }} />}
      {ok.map((v, i) => (
        <span key={i} className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary/70" style={{ left: `${((v - lo) / (hi - lo)) * 100}%` }} title={num(v)} />
      ))}
    </div>
  );
}

function GACard({ ga }: { ga: GASummary }) {
  const c = useChartColors();
  const option = useMemo(
    () => ({
      grid: { left: 52, right: 52, top: 30, bottom: 34 },
      legend: { top: 0, textStyle: { color: c.muted, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
      tooltip: { ...baseTooltip(c), trigger: "axis" },
      xAxis: { type: "category", name: "generation", nameLocation: "middle", nameGap: 22, data: ga.history.map((h) => h.generation), ...axisStyle(c), splitLine: { show: false } },
      yAxis: [
        { type: "value", name: "best fitness", scale: true, ...axisStyle(c) },
        { type: "value", name: "features", minInterval: 1, ...axisStyle(c), splitLine: { show: false } },
      ],
      series: [
        { name: "Best fitness", type: "line", data: ga.history.map((h) => h.best_fitness), symbolSize: 5, lineStyle: { width: 2, color: c.primary }, itemStyle: { color: c.primary } },
        { name: "Features in best subset", type: "line", step: "end", yAxisIndex: 1, data: ga.history.map((h) => h.n_features), symbol: "none", lineStyle: { width: 1.5, type: "dashed", color: c.persistence }, itemStyle: { color: c.persistence } },
      ],
    }),
    [ga.history, c],
  );
  const settings = Object.entries(ga.settings ?? {});
  return (
    <Card>
      <CardHeader
        title={<span className="inline-flex items-center gap-2"><Dna className="size-4 text-primary" aria-hidden /> Genetic algorithm</span>}
        description="Searches feature subsets; fitness rewards accuracy and penalises size. The best few subsets then meet in a play-off scored by cross-validation."
      />
      <CardContent className="grid gap-5 lg:grid-cols-[1fr_18rem]">
        <Chart option={option} height={260} label="Genetic algorithm convergence"
          description={`Best fitness went from ${num(ga.history[0]?.best_fitness, 3)} to ${num(ga.best_fitness, 3)} over ${ga.history.length} generations.`} />
        <dl className="grid grid-cols-2 gap-3 text-sm content-start">
          <div><dt className="text-xs text-muted-foreground">Subsets evaluated</dt><dd className="font-medium tabular">{int(ga.evaluations)}</dd></div>
          <div><dt className="text-xs text-muted-foreground">Play-off CV R²</dt><dd className="font-medium tabular">{num(ga.playoff_cv_r2)}</dd></div>
          <div><dt className="text-xs text-muted-foreground">Search MSE</dt><dd className="font-medium tabular">{num(ga.search_mse, 3)}</dd></div>
          <div><dt className="text-xs text-muted-foreground">All-features MSE</dt><dd className="font-medium tabular">{num(ga.reference_mse, 3)}</dd></div>
          {ga.screened.length > 0 && (
            <div className="col-span-2">
              <dt className="text-xs text-muted-foreground">Kept by screening ({ga.screened.length})</dt>
              <dd className="mt-1 flex flex-wrap gap-1">{ga.screened.map((s) => <code key={s} className="rounded bg-muted px-1 py-0.5 text-[11px]">{s}</code>)}</dd>
            </div>
          )}
          {ga.search_argmax_changed && (
            <div className="col-span-2">
              <Alert variant="info" icon={<Info />}>The play-off picked a different subset than the search's single best: cross-validation disagreed with the search score.</Alert>
            </div>
          )}
          {settings.length > 0 && (
            <div className="col-span-2 text-xs text-muted-foreground">
              {settings.map(([k, v]) => `${k} ${String(v)}`).join(" · ")}
            </div>
          )}
        </dl>
      </CardContent>
    </Card>
  );
}

function KeyValues({ title, rows }: { title?: string; rows: [string, unknown][] }) {
  if (!rows.length) return null;
  return (
    <div>
      {title && <div className="mb-1.5 text-xs font-medium text-muted-foreground">{title}</div>}
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="font-mono text-muted-foreground">{k}</dt>
            <dd className="break-all font-mono">{typeof v === "number" ? (Number.isInteger(v) ? v : v.toPrecision(4)) : typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
