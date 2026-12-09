import { BookOpen, FlaskConical, Info } from "lucide-react";
import { useMemo } from "react";
import { useSearchParams } from "react-router";
import { useResearch } from "@/api/hooks";
import type { Research as ResearchData } from "@/api/types";
import { axisStyle, baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { BarList, CategoryLegend, EmptyState, ErrorState, FeatureChip, Kpi, PageHeader } from "@/components/domain";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Alert } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { categoryColor } from "@/lib/categories";
import { int, num, pct, signed } from "@/lib/format";
import { cn } from "@/lib/utils";

const TABS = ["overview", "repos", "ablation", "sensitivity", "heatmap", "method"] as const;
const TAB_LABEL: Record<(typeof TABS)[number], string> = {
  overview: "Overview",
  repos: "Per repository",
  ablation: "Category ablation",
  sensitivity: "Sensitivity",
  heatmap: "Feature heatmap",
  method: "Methodology",
};

export default function Research() {
  const q = useResearch();
  const [sp, setSp] = useSearchParams();
  const tab = (TABS as readonly string[]).includes(sp.get("tab") ?? "") ? (sp.get("tab") as string) : "overview";

  return (
    <div className="mx-auto max-w-7xl px-5 py-8 lg:px-8">
      <PageHeader
        title="Research results"
        description="The thesis experiments behind ChangeRadar: does a genetic algorithm choosing the features beat simpler ways of building the same model? Numbers come straight from the lab result files."
      />
      {q.isLoading ? (
        <div className="space-y-4">
          <Skeleton className="h-10 w-96" />
          <Skeleton className="h-80" />
        </div>
      ) : q.error || !q.data ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : !q.data.repos.length ? (
        <EmptyState title="No research results on this server" icon={<FlaskConical />}>
          The lab result files were not found. {q.data.missing.length ? `Missing: ${q.data.missing.join(", ")}.` : null}
        </EmptyState>
      ) : (
        <Tabs value={tab} onValueChange={(v) => setSp({ tab: v }, { replace: true })}>
          <TabsList className="mb-5 flex-wrap h-auto">
            {TABS.map((t) => (
              <TabsTrigger key={t} value={t}>{TAB_LABEL[t]}</TabsTrigger>
            ))}
          </TabsList>
          <TabsContent value="overview"><Overview r={q.data} /></TabsContent>
          <TabsContent value="repos"><Repos r={q.data} /></TabsContent>
          <TabsContent value="ablation"><Ablation r={q.data} /></TabsContent>
          <TabsContent value="sensitivity"><Sensitivity r={q.data} /></TabsContent>
          <TabsContent value="heatmap"><Heatmap r={q.data} /></TabsContent>
          <TabsContent value="method"><Method r={q.data} /></TabsContent>
        </Tabs>
      )}
    </div>
  );
}

function armLabel(r: ResearchData, key: string) {
  return r.arms.find((a) => a.key === key)?.label ?? key;
}

function Overview({ r }: { r: ResearchData }) {
  const c = useChartColors();
  const ga = r.arms[0];
  const best = Object.entries(r.mean_r2).sort((a, b) => b[1] - a[1])[0];

  const option = useMemo(
    () => ({
      grid: { left: 8, right: 24, top: 28, bottom: 8, containLabel: true },
      legend: { top: 0, textStyle: { color: c.muted, fontSize: 11 }, itemWidth: 14, itemHeight: 8 },
      tooltip: { ...baseTooltip(c), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: number) => num(v, 3) },
      xAxis: { type: "value", name: "R²", ...axisStyle(c) },
      yAxis: { type: "category", inverse: true, data: r.arms.map((a) => a.label), ...axisStyle(c) },
      series: [
        { name: "Mean R²", type: "bar", barMaxWidth: 18, data: r.arms.map((a, i) => ({ value: r.mean_r2[a.key] ?? null, itemStyle: { color: i === 0 ? c.primary : c.random, borderRadius: [0, 3, 3, 0] } })) },
        { name: "Median R²", type: "scatter", symbol: "diamond", symbolSize: 11, itemStyle: { color: c.persistence }, data: r.arms.map((a) => r.median_r2[a.key] ?? null) },
      ],
    }),
    [r, c],
  );

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label="Repositories" value={int(r.repos.length)} hint="Python, Java, TypeScript and C#" />
        <Kpi label="Best by mean R²" value={best ? armLabel(r, best[0]) : "–"} hint={best ? `mean R² ${num(best[1], 3)}` : undefined} />
        <Kpi label="Features the GA keeps" value={num(r.mean_ga_k, 1)} hint={`of ${num(r.mean_features_available, 1)} available on average`} />
        <Kpi label={`${ga?.label ?? "GA"} wins outright`} value={`${r.best_counts[ga?.key ?? ""] ?? 0} of ${r.repos.length}`} hint="repositories where it has the top R²" />
      </div>

      <div className="grid gap-5 lg:grid-cols-[1.2fr_1fr]">
        <Card>
          <CardHeader title="Accuracy by method" description="R² averaged over 5 outer folds, then over repositories. Diamonds mark the median repository." />
          <CardContent>
            <Chart option={option} height={260} label="Mean and median R² for each method"
              description={r.arms.map((a) => `${a.label}: mean ${num(r.mean_r2[a.key], 3)}, median ${num(r.median_r2[a.key], 3)}`).join("; ")} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader title={`${ga?.label ?? "GA"} against each alternative`} description="Per-repository head-to-head on fold-mean R²." />
          <CardContent className="px-2">
            <table className="w-full text-sm tabular">
              <thead className="text-xs text-muted-foreground">
                <tr>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Versus</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">GA better</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">GA worse</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Tied</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Mean ΔR²</th>
                </tr>
              </thead>
              <tbody>
                {r.wins.map((w) => (
                  <tr key={w.arm} className="border-t">
                    <th scope="row" className="px-3 py-2 text-left font-normal">{armLabel(r, w.arm)}</th>
                    <td className="px-3 py-2 text-right">{w.ga_wins}</td>
                    <td className="px-3 py-2 text-right">{w.ga_losses}</td>
                    <td className="px-3 py-2 text-right text-muted-foreground">{w.ties}</td>
                    <td className={cn("px-3 py-2 text-right font-medium", w.mean_diff > 0 ? "text-success" : w.mean_diff < 0 ? "text-destructive" : "")}>{signed(w.mean_diff, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="px-3 pt-2 text-xs text-muted-foreground">ΔR² is the GA-ANN's R² minus the other method's, averaged over repositories.</p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader title="All averages" />
        <CardContent className="px-2">
          <table className="w-full text-sm tabular">
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th scope="col" className="px-3 py-2 text-left font-medium">Method</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Mean R²</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Median R²</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Mean Spearman ρ</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Mean top-20% capture</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Best on</th>
              </tr>
            </thead>
            <tbody>
              {r.arms.map((a) => (
                <tr key={a.key} className="border-t">
                  <th scope="row" className="px-3 py-2 text-left font-normal">
                    <div className="font-medium">{a.label}</div>
                    <div className="text-xs text-muted-foreground">{a.description}</div>
                  </th>
                  <td className="px-3 py-2 text-right">{num(r.mean_r2[a.key], 3)}</td>
                  <td className="px-3 py-2 text-right">{num(r.median_r2[a.key], 3)}</td>
                  <td className="px-3 py-2 text-right">{num(r.mean_spearman[a.key], 3)}</td>
                  <td className="px-3 py-2 text-right">{pct(r.mean_capture20[a.key])}</td>
                  <td className="px-3 py-2 text-right">{r.best_counts[a.key] ?? 0} repos</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
      <Alert variant="info" icon={<Info />} title="Reading these numbers">
        Means are sensitive to a few hard repositories, so the median and the head-to-head counts are shown next to them. Small
        differences between methods are within the spread you get from changing the random seed.
      </Alert>
    </div>
  );
}

function bestKey(vals: Record<string, number | null>): string | null {
  let k: string | null = null;
  let v = -Infinity;
  for (const [kk, vv] of Object.entries(vals)) if (vv != null && vv > v) { v = vv; k = kk; }
  return k;
}

function Repos({ r }: { r: ResearchData }) {
  return (
    <Card>
      <CardHeader title="Every repository" description="Fold-mean R² per method; the best in each row is bold. Expand a row to see the features the GA chose." action={<CategoryLegend />} />
      <CardContent className="px-2">
        <div className="overflow-x-auto scrollbar-thin">
          <table className="w-full min-w-[52rem] text-sm tabular">
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th scope="col" className="px-3 py-2 text-left font-medium">Repository</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Files</th>
                {r.arms.map((a) => <th key={a.key} scope="col" className="px-3 py-2 text-right font-medium">{a.label}</th>)}
                <th scope="col" className="px-3 py-2 text-right font-medium">GA k</th>
              </tr>
            </thead>
            <tbody>
              {r.repos.map((repo) => {
                const bk = bestKey(repo.r2);
                return (
                  <tr key={repo.name} className="border-t align-top">
                    <th scope="row" className="px-3 py-2 text-left font-normal">
                      <details>
                        <summary className="cursor-pointer font-mono font-medium">{repo.name}</summary>
                        <div className="mt-2 flex max-w-md flex-wrap gap-1">
                          {repo.ga_features.map((f) => <FeatureChip key={f} label={featureLabel(r, f)} category={featureCat(r, f)} />)}
                        </div>
                      </details>
                      <div className="text-xs text-muted-foreground">
                        {repo.language} · <a href={repo.url} target="_blank" rel="noreferrer" className="hover:underline">GitHub</a>
                      </div>
                    </th>
                    <td className="px-3 py-2 text-right">{int(repo.n_rows)}</td>
                    {r.arms.map((a) => (
                      <td key={a.key} className={cn("px-3 py-2 text-right", a.key === bk ? "font-semibold" : "text-muted-foreground")}>
                        {num(repo.r2[a.key], 3)}
                        {a.key === bk && <span className="sr-only"> (best)</span>}
                      </td>
                    ))}
                    <td className="px-3 py-2 text-right">{repo.ga_k}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}

function featureLabel(r: ResearchData, f: string): string {
  const i = r.heatmap.features.indexOf(f);
  return i >= 0 ? r.heatmap.labels[i] : f;
}

function featureCat(r: ResearchData, f: string): string {
  const i = r.heatmap.features.indexOf(f);
  return i >= 0 ? r.heatmap.categories[i] : "A";
}

function Ablation({ r }: { r: ResearchData }) {
  return (
    <div className="space-y-5">
      <Card>
        <CardHeader title="Which feature categories matter?" description="The All-Features ANN retrained on each combination of categories. A = structural, B = textual, C = evolutionary." />
        <CardContent>
          <BarList
            rows={r.ablation_arms.map((a) => ({ name: a.key, value: Math.max(0, r.ablation_mean[a.key] ?? 0), label: <span className="font-sans">{a.label} <span className="text-muted-foreground">· {a.description}</span></span> }))}
            format={(v) => num(v, 3)}
          />
          <p className="mt-2 text-xs text-muted-foreground">Mean R² across repositories (negative means are drawn as zero).</p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader title="Per repository" />
        <CardContent className="px-2">
          <div className="overflow-x-auto scrollbar-thin">
            <table className="w-full min-w-[44rem] text-sm tabular">
              <thead className="text-xs text-muted-foreground">
                <tr>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Repository</th>
                  {r.ablation_arms.map((a) => <th key={a.key} scope="col" className="px-3 py-2 text-right font-medium">{a.label}</th>)}
                </tr>
              </thead>
              <tbody>
                {r.ablation.map((row) => (
                  <tr key={row.name} className="border-t">
                    <th scope="row" className="px-3 py-2 text-left font-mono font-normal">{row.name}</th>
                    {r.ablation_arms.map((a) => (
                      <td key={a.key} className={cn("px-3 py-2 text-right", a.key === row.best ? "font-semibold" : "text-muted-foreground")}>{num(row.r2[a.key], 3)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
              <tfoot className="border-t-2">
                <tr>
                  <th scope="row" className="px-3 py-2 text-left font-medium">Mean</th>
                  {r.ablation_arms.map((a) => <td key={a.key} className="px-3 py-2 text-right font-medium">{num(r.ablation_mean[a.key], 3)}</td>)}
                </tr>
                <tr>
                  <th scope="row" className="px-3 py-2 text-left font-normal text-muted-foreground">Best on</th>
                  {r.ablation_arms.map((a) => <td key={a.key} className="px-3 py-2 text-right text-muted-foreground">{r.ablation_best_counts[a.key] ?? 0}</td>)}
                </tr>
              </tfoot>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function Sensitivity({ r }: { r: ResearchData }) {
  const s = r.sensitivity_settings;
  return (
    <Card>
      <CardHeader title="How sensitive is the GA to its settings?" description="β weighs subset size against accuracy in the fitness. Each cell shows R² and, below it, how many features the GA kept." />
      <CardContent className="px-2">
        <div className="overflow-x-auto scrollbar-thin">
          <table className="w-full min-w-[40rem] text-sm tabular">
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th scope="col" className="px-3 py-2 text-left font-medium">Repository</th>
                {s.map((x) => <th key={x.key} scope="col" className="px-3 py-2 text-right font-medium" title={x.description}>{x.label}</th>)}
              </tr>
            </thead>
            <tbody>
              {r.sensitivity.map((row) => (
                <tr key={row.name} className="border-t">
                  <th scope="row" className="px-3 py-2 text-left font-mono font-normal">{row.name}</th>
                  {s.map((x) => {
                    const cell = row.settings[x.key] ?? {};
                    return (
                      <td key={x.key} className="px-3 py-2 text-right">
                        <div>{num(cell.r2, 3)}</div>
                        <div className="text-[11px] text-muted-foreground">k = {cell.k ?? "–"}</div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
            <tfoot className="border-t-2">
              <tr>
                <th scope="row" className="px-3 py-2 text-left font-medium">Mean</th>
                {s.map((x) => (
                  <td key={x.key} className="px-3 py-2 text-right font-medium">
                    <div>{num(r.sensitivity_mean[x.key]?.r2, 3)}</div>
                    <div className="text-[11px] font-normal text-muted-foreground">k = {num(r.sensitivity_mean[x.key]?.k, 1)}</div>
                  </td>
                ))}
              </tr>
            </tfoot>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}

function Heatmap({ r }: { r: ResearchData }) {
  const c = useChartColors();
  const h = r.heatmap;
  const option = useMemo(() => {
    const data: [number, number, number][] = [];
    h.matrix.forEach((row, fi) => row.forEach((v, ri) => data.push([ri, fi, v])));
    return {
      grid: { left: 8, right: 8, top: 8, bottom: 8, containLabel: true },
      tooltip: {
        ...baseTooltip(c),
        formatter: (p: { data: [number, number, number] }) =>
          `<b>${h.labels[p.data[1]]}</b> in <span style="font-family:monospace">${h.repos[p.data[0]]}</span>: ${p.data[2] ? "chosen by the GA" : "not chosen"}`,
      },
      xAxis: { type: "category", data: h.repos, ...axisStyle(c), axisLabel: { ...axisStyle(c).axisLabel, rotate: 55, fontSize: 10 }, splitLine: { show: false } },
      yAxis: {
        type: "category",
        inverse: true,
        data: h.labels,
        ...axisStyle(c),
        axisLabel: { ...axisStyle(c).axisLabel, color: (_: unknown, i: number) => categoryColor(h.categories[i], c.dark) },
        splitLine: { show: false },
      },
      visualMap: { show: false, min: 0, max: 1, inRange: { color: [c.dark ? "#1f2937" : "#f3f4f6", c.primary] } },
      series: [{ type: "heatmap", data, itemStyle: { borderColor: c.bg, borderWidth: 1 } }],
    };
  }, [h, c]);
  const n = h.repos.length || 1;

  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_20rem]">
      <Card>
        <CardHeader title="Which features the GA chose, per repository" description="Filled cells: the feature is in the GA's final subset. Label colour shows the category." action={<CategoryLegend />} />
        <CardContent>
          <Chart option={option} height={Math.max(360, h.features.length * 22 + 90)} label="Heatmap of features chosen by the genetic algorithm in each repository"
            description={h.labels.map((l, i) => `${l}: chosen in ${h.frequency[i]} of ${n} repositories`).join("; ")} />
        </CardContent>
      </Card>
      <Card>
        <CardHeader title="How often each feature is chosen" />
        <CardContent>
          <BarList
            rows={h.labels
              .map((l, i) => ({ name: h.features[i], value: h.frequency[i] / n, label: <span className="font-sans">{l}</span>, color: categoryColor(h.categories[i], c.dark) }))
              .sort((a, b) => b.value - a.value)}
          />
        </CardContent>
      </Card>
    </div>
  );
}

function Method({ r }: { r: ResearchData }) {
  const p = r.protocol;
  const entries = Object.entries(p);
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card>
        <CardHeader title={<span className="inline-flex items-center gap-2"><BookOpen className="size-4 text-primary" aria-hidden />Protocol</span>} />
        <CardContent>
          <dl className="space-y-2.5 text-sm">
            {entries.map(([k, v]) => (
              <div key={k}>
                <dt className="text-xs font-medium text-muted-foreground">{k.replace(/_/g, " ")}</dt>
                <dd className="mt-0.5">
                  {v && typeof v === "object" ? (
                    <span className="font-mono text-xs">{Object.entries(v as Record<string, unknown>).map(([a, b]) => `${a.replace(/_/g, " ")} ${String(b)}`).join(" · ")}</span>
                  ) : (
                    String(v)
                  )}
                </dd>
              </div>
            ))}
          </dl>
        </CardContent>
      </Card>
      <div className="space-y-5">
        <Card>
          <CardHeader title="Methods compared" />
          <CardContent>
            <dl className="space-y-2 text-sm">
              {r.arms.map((a) => (
                <div key={a.key}><dt className="font-medium">{a.label}</dt><dd className="text-muted-foreground">{a.description}</dd></div>
              ))}
            </dl>
          </CardContent>
        </Card>
        <Card>
          <CardHeader title="Ablation and sensitivity settings" />
          <CardContent>
            <dl className="space-y-1.5 text-sm">
              {[...r.ablation_arms, ...r.sensitivity_settings].map((a) => (
                <div key={a.key} className="flex gap-2"><dt className="w-36 shrink-0 font-medium">{a.label}</dt><dd className="text-muted-foreground">{a.description}</dd></div>
              ))}
            </dl>
          </CardContent>
        </Card>
        {r.missing.length > 0 && (
          <Alert variant="warning" title="Some result files were missing">{r.missing.join(", ")}</Alert>
        )}
      </div>
    </div>
  );
}
