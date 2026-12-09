import { Flame, History, MoveVertical } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { useTreemap } from "@/api/hooks";
import type { TreeNode } from "@/api/types";
import { baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { ErrorState } from "@/components/domain";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { approx, int } from "@/lib/format";
import { BAND_INFO, DIVERGING_STOPS, RISK_STOPS, scaleColor, textOn } from "@/lib/risk";
import { useAnalysisCtx, useOpenFile } from "./context";

type Mode = "risk" | "actual" | "delta";

const MODES: Record<Mode, { label: string; legend: [string, string, string]; stops: string[] }> = {
  risk: { label: "Predicted risk", legend: ["lower risk", "median file", "higher risk"], stops: RISK_STOPS },
  actual: { label: "Last 12 months", legend: ["quiet", "median file", "busy"], stops: RISK_STOPS },
  delta: { label: "Change vs last year", legend: ["cooling down", "same rank", "heating up"], stops: DIVERGING_STOPS },
};

/** Percentile points that map to the ends of the diverging scale. */
const DELTA_RANGE = 50;

function colorFor(n: TreeNode, mode: Mode): string {
  if (mode === "risk") return scaleColor(n.percentile / 100, RISK_STOPS);
  if (mode === "actual") return scaleColor(n.actual_percentile / 100, RISK_STOPS);
  return scaleColor((n.delta + DELTA_RANGE) / (2 * DELTA_RANGE), DIVERGING_STOPS);
}

interface TmNode {
  name: string;
  value: number;
  path: string;
  node: TreeNode;
  itemStyle: { color: string };
  label: { color: string };
  upperLabel?: { color: string };
  children?: TmNode[];
}

function toEcharts(n: TreeNode, mode: Mode): TmNode {
  const color = colorFor(n, mode);
  const fg = textOn(color);
  return {
    name: n.name,
    value: n.value,
    path: n.path,
    node: n,
    itemStyle: { color },
    label: { color: fg },
    upperLabel: n.children ? { color: fg } : undefined,
    children: n.children?.map((c) => toEcharts(c, mode)),
  };
}

export default function MapTab() {
  const { analysis } = useAnalysisCtx();
  const q = useTreemap(analysis.id);
  const [mode, setMode] = useState<Mode>("risk");
  const openFile = useOpenFile();
  const c = useChartColors();

  const option = useMemo(() => {
    if (!q.data) return null;
    const data = (q.data.children ?? []).map((k) => toEcharts(k, mode));
    return {
      tooltip: {
        ...baseTooltip(c),
        formatter: (p: { data?: TmNode }) => {
          const n = p.data?.node;
          if (!n) return "";
          const esc = (s: string) => s.replace(/[&<>"]/g, (ch) => `&#${ch.charCodeAt(0)};`);
          const lines = [
            `<div style="font-family:'JetBrains Mono',monospace;font-weight:600;max-width:320px;word-break:break-all">${esc(n.path || n.name)}</div>`,
            n.children ? `${int(n.n_files)} files · ${int(n.value)} lines` : `${int(n.value)} lines`,
            `Predicted: <b>${approx(n.predicted)}</b> commits` + (n.band ? ` · ${BAND_INFO[n.band].label}` : ""),
            `Last 12 months: ${int(n.actual)} commits`,
            `Risk percentile ${Math.round(n.percentile)} · last year ${Math.round(n.actual_percentile)} (${n.delta >= 0 ? "+" : "−"}${Math.abs(Math.round(n.delta))})`,
          ];
          if (n.driver) lines.push(`Top driver: ${esc(n.driver)}`);
          if (!n.children) lines.push(`<span style="opacity:.7">Click to see why</span>`);
          return lines.join("<br/>");
        },
      },
      series: [
        {
          type: "treemap",
          name: "repository",
          data,
          roam: false,
          nodeClick: "zoomToNode",
          leafDepth: 3,
          visibleMin: 80,
          width: "100%",
          height: "88%",
          top: 0,
          breadcrumb: {
            show: true,
            bottom: 4,
            left: 0,
            itemStyle: { color: c.dark ? "#1f2937" : "#f3f4f6", borderColor: c.axis, textStyle: { color: c.text } },
            emphasis: { itemStyle: { color: c.dark ? "#374151" : "#e5e7eb" } },
          },
          label: { show: true, fontSize: 11, overflow: "truncate", formatter: "{b}" },
          upperLabel: { show: true, height: 18, fontSize: 11, fontWeight: 600 },
          itemStyle: { borderColor: c.bg, borderWidth: 1, gapWidth: 1 },
          levels: [
            { itemStyle: { borderColor: c.bg, borderWidth: 3, gapWidth: 3 } },
            { itemStyle: { borderColor: c.bg, borderWidth: 2, gapWidth: 2 } },
            { itemStyle: { borderColor: c.bg, borderWidth: 1, gapWidth: 1 } },
          ],
        },
      ],
    };
  }, [q.data, mode, c]);

  const topFolders = useMemo(
    () =>
      [...(q.data?.children ?? [])]
        .filter((k) => k.children)
        .sort((a, b) => b.predicted - a.predicted)
        .slice(0, 5),
    [q.data],
  );

  if (q.isLoading) return <Skeleton className="h-[36rem]" />;
  if (q.error || !q.data || !option) return <ErrorState error={q.error} onRetry={() => q.refetch()} />;

  const m = MODES[mode];
  const description =
    `Treemap of ${int(q.data.n_files)} files; area is lines of code, colour is ${m.label.toLowerCase()}. ` +
    `Folders with the most predicted change: ` +
    topFolders.map((f) => `${f.path} (${approx(f.predicted)} commits, ${int(f.n_files)} files)`).join("; ") +
    ".";

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader
          title="Where change will land"
          description="Each rectangle is a file, sized by lines of code and grouped by folder. Click a folder to zoom in; click a file to see why."
          action={
            <ToggleGroup type="single" value={mode} onValueChange={(v) => v && setMode(v as Mode)} aria-label="Colour by">
              <ToggleGroupItem value="risk"><Flame /> Predicted risk</ToggleGroupItem>
              <ToggleGroupItem value="actual"><History /> Last 12 months</ToggleGroupItem>
              <ToggleGroupItem value="delta"><MoveVertical /> Change</ToggleGroupItem>
            </ToggleGroup>
          }
        />
        <CardContent>
          <Chart
            option={option}
            height="min(70vh, 40rem)"
            label={`Treemap of the repository coloured by ${m.label.toLowerCase()}`}
            description={description}
            onClick={(p) => {
              const d = (p as { data?: TmNode }).data;
              if (d && !d.children && d.path) openFile(d.path);
            }}
          />
          <Legend mode={mode} />
        </CardContent>
      </Card>
      <p className="text-xs text-muted-foreground">
        Prefer a list? The <Link className="underline hover:text-foreground" to={`/a/${analysis.id}/files?sort=percentile&order=desc`}>Files tab</Link> has
        the same data, sortable and searchable.
      </p>
    </div>
  );
}

function Legend({ mode }: { mode: Mode }) {
  const m = MODES[mode];
  const grad = `linear-gradient(to right, ${m.stops.join(", ")})`;
  return (
    <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
      <span className="font-medium text-foreground">{m.label}</span>
      <div className="w-full max-w-sm">
        <div className="h-2.5 rounded-full ring-1 ring-inset ring-black/10 dark:ring-white/10" style={{ background: grad }} aria-hidden />
        <div className="mt-1 flex justify-between">
          <span>{m.legend[0]}</span>
          <span>{m.legend[1]}</span>
          <span>{m.legend[2]}</span>
        </div>
      </div>
      {mode === "delta" && (
        <span>Rank percentile now minus last year's, capped at ±{DELTA_RANGE} points.</span>
      )}
      {mode === "actual" && <span>Real commit counts, as a rank percentile.</span>}
      {mode === "risk" && <span>Folders show their files' average, weighted by size.</span>}
    </div>
  );
}
