import { ArrowDownRight, ArrowLeftRight, ArrowUpRight, CircleCheck, Flame, GitCompareArrows } from "lucide-react";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { useAnalyses, useCompare } from "@/api/hooks";
import { prettyFeature, useFeatureMap } from "@/api/features";
import type { AnalysisListItem, CompareOut, CompareSide, RankMove } from "@/api/types";
import { BandBadge, CategoryLegend, EmptyState, ErrorState, FeatureChip, PageHeader, TrustBadge } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Label, Select } from "@/components/ui/input";
import { Alert } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { approx, date, int, num, pct, sha7 } from "@/lib/format";
import { cn } from "@/lib/utils";

export default function Compare() {
  const [sp, setSp] = useSearchParams();
  const a = sp.get("a");
  const b = sp.get("b");
  const list = useAnalyses({ status: "done", limit: 200 });
  const q = useCompare(a, b);

  const set = (patch: Record<string, string | null>) =>
    setSp((prev) => {
      const n = new URLSearchParams(prev);
      for (const [k, v] of Object.entries(patch)) {
        if (v) n.set(k, v);
        else n.delete(k);
      }
      return n;
    });

  return (
    <div className="mx-auto max-w-6xl px-5 py-8 lg:px-8">
      <PageHeader
        title="Compare analyses"
        description="Two snapshots of the same repository show how risk moved; two different repositories show how the models differ."
      />
      <Card className="mb-6">
        <CardContent className="flex flex-wrap items-end gap-3 pt-5">
          <Picker label="Analysis A" value={a} options={list.data} loading={list.isLoading} onChange={(v) => set({ a: v })} />
          <Button variant="ghost" size="icon" aria-label="Swap A and B" onClick={() => set({ a: b, b: a })} disabled={!a && !b}>
            <ArrowLeftRight />
          </Button>
          <Picker label="Analysis B" value={b} options={list.data} loading={list.isLoading} onChange={(v) => set({ b: v })} />
        </CardContent>
      </Card>

      {!a || !b ? (
        <EmptyState title="Pick two finished analyses" icon={<GitCompareArrows />}
          action={<Button asChild variant="outline" size="sm"><Link to="/analyses">Browse analyses</Link></Button>}>
          Tip: tick two rows on the Analyses page and press Compare.
        </EmptyState>
      ) : a === b ? (
        <Alert variant="warning" title="That is the same analysis twice">Choose a different one for B.</Alert>
      ) : q.isLoading ? (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2"><Skeleton className="h-32" /><Skeleton className="h-32" /></div>
          <Skeleton className="h-72" />
        </div>
      ) : q.error || !q.data ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : (
        <CompareBody d={q.data} />
      )}
    </div>
  );
}

function Picker({ label, value, options, loading, onChange }: {
  label: string; value: string | null; options: AnalysisListItem[] | undefined; loading: boolean; onChange: (v: string | null) => void;
}) {
  const id = `pick-${label.slice(-1)}`;
  const known = !value || options?.some((o) => o.id === value);
  return (
    <div className="min-w-64 flex-1">
      <Label htmlFor={id} className="mb-1 block">{label}</Label>
      <Select id={id} className="w-full" value={value ?? ""} disabled={loading} onChange={(e) => onChange(e.target.value || null)}>
        <option value="">{loading ? "Loading…" : "Choose an analysis"}</option>
        {!known && value && <option value={value}>{value}</option>}
        {options?.map((o) => (
          <option key={o.id} value={o.id}>
            {o.owner}/{o.name} · {date(o.as_of)} · {o.mode} · {o.window_months} mo
          </option>
        ))}
      </Select>
    </div>
  );
}

function CompareBody({ d }: { d: CompareOut }) {
  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-2">
        <SideCard tag="A" side={d.a} />
        <SideCard tag="B" side={d.b} />
      </div>
      <MetricsCard a={d.a} b={d.b} />
      <FeaturesCard a={d.a} b={d.b} />
      {d.same_repo && d.files ? (
        <>
          <Card>
            <CardHeader title="How the ranking moved" description={`${int(d.files.n_common)} files exist in both snapshots.`} />
            <CardContent>
              <p className="text-sm">
                Rank correlation between the two predictions: <b className="tabular">{num(d.files.rank_correlation)}</b>
                <span className="text-muted-foreground"> (1 = identical order).</span>
              </p>
            </CardContent>
          </Card>
          <div className="grid gap-5 lg:grid-cols-2">
            <MovesCard title="Rising" icon={<ArrowUpRight className="text-[#b45309] dark:text-[#fbbf24]" />} rows={d.files.moved_up} />
            <MovesCard title="Falling" icon={<ArrowDownRight className="text-[#2563eb] dark:text-[#60a5fa]" />} rows={d.files.moved_down} />
            <MovesCard title="New hotspots" icon={<Flame className="text-[#cc4c02]" />} rows={d.files.new_hotspots} />
            <MovesCard title="No longer hotspots" icon={<CircleCheck className="text-success" />} rows={d.files.resolved} />
          </div>
        </>
      ) : !d.same_repo ? (
        <Alert variant="info" title="Different repositories">File-level movement is only shown for two snapshots of the same repository.</Alert>
      ) : null}
    </div>
  );
}

function SideCard({ tag, side }: { tag: string; side: CompareSide }) {
  const a = side.analysis;
  return (
    <Card>
      <CardContent className="pt-4">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <Badge variant="outline" className="mb-1">{tag}</Badge>
            <Link to={`/a/${a.id}/overview`} className="block truncate font-mono text-base font-semibold hover:underline">{a.owner}/{a.name}</Link>
            <div className="text-xs text-muted-foreground tabular">
              @ <span className="font-mono">{sha7(a.commit_sha)}</span> · {date(a.as_of)} · {a.mode === "full" ? "Full" : "Quick"} · {a.window_months}-month window
            </div>
          </div>
          <TrustBadge trust={a.summary?.trust} />
        </div>
      </CardContent>
    </Card>
  );
}

function MetricsCard({ a, b }: { a: CompareSide; b: CompareSide }) {
  type R = { label: string; fa: (s: CompareSide) => number | null | undefined; fmt: (v: number | null | undefined) => string; higher?: boolean };
  const rows: R[] = [
    { label: "Files analysed", fa: (s) => s.analysis.summary?.n_files, fmt: int },
    { label: "Features used", fa: (s) => s.model?.n_selected, fmt: int },
    { label: "CV R²", fa: (s) => s.model?.cv.arms[0]?.r2, fmt: (v) => num(v), higher: true },
    { label: "CV Spearman ρ", fa: (s) => s.model?.cv.arms[0]?.spearman, fmt: (v) => num(v), higher: true },
    { label: "Backtest top-20% capture", fa: (s) => s.backtest?.metrics?.model.capture20, fmt: (v) => pct(v), higher: true },
    { label: "… last year's counts", fa: (s) => s.backtest?.metrics?.persistence.capture20, fmt: (v) => pct(v) },
    { label: "Backtest Spearman ρ", fa: (s) => s.backtest?.metrics?.model.spearman, fmt: (v) => num(v), higher: true },
    { label: "Change held by top 20% of files", fa: (s) => s.analysis.summary?.top20_share, fmt: (v) => pct(v) },
  ];
  return (
    <Card>
      <CardHeader title="Side by side" />
      <CardContent className="px-2">
        <table className="w-full text-sm tabular">
          <thead className="text-xs text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2 text-left font-medium">Measure</th>
              <th scope="col" className="px-3 py-2 text-right font-medium">A</th>
              <th scope="col" className="px-3 py-2 text-right font-medium">B</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const va = r.fa(a);
              const vb = r.fa(b);
              const win = r.higher && va != null && vb != null && va !== vb ? (va > vb ? "a" : "b") : null;
              return (
                <tr key={r.label} className="border-t">
                  <th scope="row" className="px-3 py-2 text-left font-normal">{r.label}</th>
                  <td className={cn("px-3 py-2 text-right", win === "a" && "font-semibold text-success")}>{r.fmt(va)}</td>
                  <td className={cn("px-3 py-2 text-right", win === "b" && "font-semibold text-success")}>{r.fmt(vb)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="px-3 pt-2 text-xs text-muted-foreground">Green marks the higher value where higher is better. Differences of a few points are within normal run-to-run noise.</p>
      </CardContent>
    </Card>
  );
}

function FeaturesCard({ a, b }: { a: CompareSide; b: CompareSide }) {
  const fmap = useFeatureMap();
  const sa = new Set(a.model?.selected_features ?? a.analysis.summary?.selected_features ?? []);
  const sb = new Set(b.model?.selected_features ?? b.analysis.summary?.selected_features ?? []);
  const both = [...sa].filter((f) => sb.has(f));
  const onlyA = [...sa].filter((f) => !sb.has(f));
  const onlyB = [...sb].filter((f) => !sa.has(f));
  const chip = (f: string, muted = false) => (
    <FeatureChip key={f} label={fmap[f]?.label ?? prettyFeature(f)} category={fmap[f]?.category ?? "A"} muted={muted} />
  );
  const group = (title: string, items: string[], muted = false): ReactNode => (
    <div>
      <div className="mb-1.5 text-xs font-medium text-muted-foreground">{title} ({items.length})</div>
      <div className="flex flex-wrap gap-1.5">{items.length ? items.map((f) => chip(f, muted)) : <span className="text-xs text-muted-foreground">none</span>}</div>
    </div>
  );
  return (
    <Card>
      <CardHeader title="Features each model uses" action={<CategoryLegend />} />
      <CardContent className="grid gap-4 md:grid-cols-3">
        {group("Both", both)}
        {group("Only A", onlyA, true)}
        {group("Only B", onlyB, true)}
      </CardContent>
    </Card>
  );
}

function MovesCard({ title, icon, rows }: { title: string; icon: ReactNode; rows: RankMove[] }) {
  return (
    <Card>
      <CardHeader title={<span className="inline-flex items-center gap-2 [&_svg]:size-4">{icon}{title}</span>} />
      <CardContent className="px-2">
        {rows.length ? (
          <ul className="divide-y">
            {rows.map((r) => (
              <li key={r.path} className="flex items-center gap-2 px-3 py-1.5 text-xs">
                <span className="min-w-0 flex-1 truncate font-mono" title={r.path}>{r.path}</span>
                {r.band_a ? <BandBadge band={r.band_a} compact /> : <span className="text-muted-foreground">new</span>}
                <span aria-hidden className="text-muted-foreground">→</span>
                <span className="sr-only">to</span>
                {r.band_b ? <BandBadge band={r.band_b} compact /> : <span className="text-muted-foreground">gone</span>}
                <span className="w-16 text-right tabular text-muted-foreground" title="predicted commits A → B">
                  {r.predicted_b != null ? approx(r.predicted_b) : "–"}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="px-3 text-sm text-muted-foreground">None.</p>
        )}
      </CardContent>
    </Card>
  );
}
