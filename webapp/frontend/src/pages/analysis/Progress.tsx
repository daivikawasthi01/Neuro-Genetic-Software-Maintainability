import { Bell, BellRing, CircleStop, Dna, Loader2, RotateCcw, ScrollText, TriangleAlert, XCircle } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { errorMessage } from "@/api/client";
import { prettyFeature, useFeatureMap } from "@/api/features";
import { useCancel, useRetry } from "@/api/hooks";
import { useAnalysisEvents, type LiveState } from "@/api/sse";
import type { AnalysisOut, GAEvent } from "@/api/types";
import { axisStyle, baseTooltip, Chart, useChartColors } from "@/components/charts/Chart";
import { FeatureChip, StatusBadge, Stepper } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Alert, Collapsible } from "@/components/ui/misc";
import { Dialog } from "@/components/ui/sheet";
import { duration, num } from "@/lib/format";
import { rememberAnalysis } from "@/lib/storage";
import { cn } from "@/lib/utils";

function useElapsed(start: string | null | undefined, running: boolean) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [running]);
  if (!start) return null;
  return Math.max(0, (now - new Date(start).getTime()) / 1000);
}

function notify(a: AnalysisOut) {
  if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
  try {
    new Notification(`ChangeRadar: ${a.owner}/${a.name}`, {
      body: a.status === "done" ? "The analysis is ready." : `The analysis ${a.status}.`,
      icon: "/favicon.svg",
    });
  } catch {
    /* some browsers only allow notifications from a service worker */
  }
}

export function Progress({ analysis: a }: { analysis: AnalysisOut }) {
  const live = useAnalysisEvents(a.id, true);
  const cancel = useCancel(a.id);
  const [confirm, setConfirm] = useState(false);
  const [perm, setPerm] = useState(typeof Notification === "undefined" ? "unsupported" : Notification.permission);
  const elapsed = useElapsed(a.started_at ?? a.created_at, true);
  const running = a.status === "running";
  const pctDone = Math.round((a.progress ?? 0) * 100);

  return (
    <div className="mx-auto max-w-7xl px-5 py-8 lg:px-8">
      <NotifyOnFinish analysis={a} />
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="font-mono text-xl font-semibold">
              {a.owner}/{a.name}
            </h1>
            <StatusBadge status={a.status} />
            <Badge variant={a.mode === "full" ? "primary" : "default"}>{a.mode === "full" ? "Full" : "Quick"}</Badge>
          </div>
          <p className="mt-1 text-sm text-muted-foreground">
            {a.status === "queued"
              ? `Waiting in the queue${a.queue_position ? ` (position ${a.queue_position})` : ""}. It starts as soon as a worker is free.`
              : `Running for ${duration(elapsed)}. You can close this tab: the job keeps running and this page picks it up again.`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {perm !== "unsupported" && perm !== "granted" && (
            <Button variant="outline" size="sm" onClick={async () => setPerm(await Notification.requestPermission())}
              disabled={perm === "denied"}>
              <Bell /> {perm === "denied" ? "Notifications blocked" : "Notify me when done"}
            </Button>
          )}
          {perm === "granted" && (
            <Badge variant="outline">
              <BellRing /> You will be notified
            </Badge>
          )}
          <Button variant="outline" size="sm" onClick={() => setConfirm(true)} disabled={cancel.isPending}>
            <CircleStop /> Cancel
          </Button>
        </div>
      </div>

      <div className="mt-5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{live.lastStage?.detail ?? a.stages.find((s) => s.status === "running")?.detail ?? "Starting…"}</span>
          <span className="tabular">{pctDone}%</span>
        </div>
        <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-muted" role="progressbar" aria-valuenow={pctDone}
          aria-valuemin={0} aria-valuemax={100} aria-label="Overall progress">
          <div className="h-2 rounded-full bg-primary transition-[width] duration-500" style={{ width: `${Math.max(2, pctDone)}%` }} />
        </div>
      </div>

      {cancel.isError && (
        <Alert variant="error" className="mt-4" title="Cancel failed">
          {errorMessage(cancel.error)}
        </Alert>
      )}

      <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,22rem)_1fr]">
        <Card>
          <CardHeader title="Stages" />
          <CardContent>
            <Stepper stages={a.stages} />
          </CardContent>
        </Card>
        <div className="space-y-5">
          {a.mode === "full" ? (
            <GAPanel ga={live.ga} />
          ) : (
            <Card>
              <CardHeader title="Quick mode" />
              <CardContent className="text-sm text-muted-foreground">
                Features are chosen by screening (random-forest importance and mutual information), with default
                hyperparameters and no GA. Switch to Full mode for the thesis method with the live GA panel.
              </CardContent>
            </Card>
          )}
          <LogPanel live={live} defaultOpen={!running} />
        </div>
      </div>

      <Dialog open={confirm} onOpenChange={setConfirm} title="Cancel this analysis?"
        description="The job is stopped and its partial work is discarded. You can start it again later.">
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={() => setConfirm(false)}>
            Keep running
          </Button>
          <Button variant="destructive" onClick={() => { cancel.mutate(); setConfirm(false); }}>
            Cancel analysis
          </Button>
        </div>
      </Dialog>
    </div>
  );
}

/** Fires a browser notification when this analysis leaves queued/running: the parent
 * swaps this view for the results (or the error screen), which unmounts it. */
function NotifyOnFinish({ analysis }: { analysis: AnalysisOut }) {
  const ref = useRef(analysis);
  ref.current = analysis;
  useEffect(() => {
    return () => {
      const a = ref.current;
      fetch(`/api/v1/analyses/${a.id}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((fin: AnalysisOut | null) => {
          if (fin && ["done", "failed", "cancelled"].includes(fin.status)) notify(fin);
        })
        .catch(() => {});
    };
  }, []);
  return null;
}

function GAPanel({ ga }: { ga: GAEvent[] }) {
  const c = useChartColors();
  const fmap = useFeatureMap();
  const main = ga.filter((g) => g.phase !== "backtest");
  const bt = ga.filter((g) => g.phase === "backtest");
  const cur = (bt.length ? bt : main).at(-1);
  const option = useMemo(
    () => ({
      grid: { left: 48, right: 48, top: 30, bottom: 34 },
      tooltip: { ...baseTooltip(c), trigger: "axis" },
      legend: { top: 0, right: 0, textStyle: { color: c.muted, fontSize: 11 }, itemWidth: 14, itemHeight: 2 },
      xAxis: {
        type: "value",
        name: "generation",
        nameLocation: "middle",
        nameGap: 22,
        minInterval: 1,
        min: 1,
        max: Math.max(2, cur?.generations ?? 2),
        ...axisStyle(c),
        splitLine: { show: false },
      },
      yAxis: [
        { type: "value", name: "best fitness", scale: true, ...axisStyle(c) },
        { type: "value", name: "CV R²", scale: true, ...axisStyle(c), splitLine: { show: false } },
      ],
      series: [
        { name: "Best fitness", type: "line", data: main.map((g) => [g.generation, g.best_fitness]), symbolSize: 6,
          lineStyle: { width: 2, color: c.primary }, itemStyle: { color: c.primary } },
        { name: "CV R² (search)", type: "line", yAxisIndex: 1, data: main.map((g) => [g.generation, g.cv_r2]), symbolSize: 5,
          lineStyle: { width: 1.5, color: c.perfect }, itemStyle: { color: c.perfect } },
        ...(bt.length
          ? [{ name: "Backtest GA fitness", type: "line", data: bt.map((g) => [g.generation, g.best_fitness]), symbolSize: 5,
              lineStyle: { width: 1.5, type: "dashed", color: c.persistence }, itemStyle: { color: c.persistence } }]
          : []),
      ],
    }),
    [c, main, bt, cur?.generations],
  );
  return (
    <Card>
      <CardHeader
        title={
          <span className="inline-flex items-center gap-2">
            <Dna className="size-4 text-primary" aria-hidden /> Genetic algorithm
          </span>
        }
        description="Best fitness per generation: α·var(y)/MSE + β·(1 − k/n). Every chromosome is scored on the same fixed CV partitions; a playoff on fresh partitions picks the winner."
        action={cur ? <Badge variant="outline">gen {cur.generation}/{cur.generations}{cur.phase === "backtest" ? " · backtest" : ""}</Badge> : null}
      />
      <CardContent>
        {main.length === 0 ? (
          <div className="flex h-56 flex-col items-center justify-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="size-5 animate-spin" aria-hidden />
            The GA starts after mining and screening.
          </div>
        ) : (
          <Chart option={option} height={230} label="GA best fitness and cross-validated R² per generation"
            description={main.map((g) => `generation ${g.generation}: fitness ${num(g.best_fitness, 3)}, CV R² ${num(g.cv_r2, 3)}`).join("; ")} />
        )}
        {cur && (
          <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_auto]">
            <div>
              <div className="mb-1.5 text-xs font-medium text-muted-foreground">
                Current best subset ({cur.best_features.length} features)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {cur.best_features.map((f) => (
                  <FeatureChip key={f} label={fmap[f]?.label ?? prettyFeature(f)} category={fmap[f]?.category ?? "A"} />
                ))}
              </div>
            </div>
            <dl className="grid grid-cols-3 gap-3 text-center sm:grid-cols-1 sm:text-right">
              <div>
                <dt className="text-xs text-muted-foreground">Diversity</dt>
                <dd className="font-semibold tabular">{Math.round(cur.diversity * 100)}%</dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">CV R²</dt>
                <dd className="font-semibold tabular">{num(cur.cv_r2)}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Evaluations</dt>
                <dd className="font-semibold tabular">{cur.evaluations}</dd>
              </div>
            </dl>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function LogPanel({ live, defaultOpen }: { live: LiveState; defaultOpen?: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 80) el.scrollTop = el.scrollHeight;
  }, [live.logs.length]);
  return (
    <Card className="p-4">
      <Collapsible
        defaultOpen={defaultOpen}
        title={
          <span className="inline-flex items-center gap-2">
            <ScrollText className="size-4" aria-hidden /> Live log ({live.logs.length})
          </span>
        }
        right={
          <span className={cn("text-xs", live.connected ? "text-success" : "text-muted-foreground")}>
            {live.connected ? "● live" : live.ended ? "stream ended" : "connecting…"}
          </span>
        }
      >
        <div ref={box} className="max-h-72 overflow-y-auto rounded-lg bg-muted/60 p-3 font-mono text-xs leading-relaxed scrollbar-thin"
          role="log" aria-live="polite">
          {live.logs.length === 0 ? (
            <span className="text-muted-foreground">No log lines yet.</span>
          ) : (
            live.logs.map((l, i) => (
              <div key={l.id ?? i} className={cn("whitespace-pre-wrap break-words",
                l.level === "error" && "text-destructive", l.level === "warning" && "text-warning")}>
                <span className="text-muted-foreground">{l.ts ? new Date(l.ts).toLocaleTimeString() : ""} </span>
                {l.msg}
              </div>
            ))
          )}
        </div>
      </Collapsible>
    </Card>
  );
}

export function Failed({ analysis: a }: { analysis: AnalysisOut }) {
  const live = useAnalysisEvents(a.id, true);
  const retry = useRetry(a.id);
  const nav = useNavigate();
  const stage = a.stages.find((s) => s.key === a.error_stage);
  const cancelled = a.status === "cancelled";
  return (
    <div className="mx-auto max-w-5xl px-5 py-8 lg:px-8">
      <div className="flex flex-wrap items-center gap-2">
        <h1 className="font-mono text-xl font-semibold">
          {a.owner}/{a.name}
        </h1>
        <StatusBadge status={a.status} />
      </div>
      <Card className={cn("mt-5 border-l-4", cancelled ? "border-l-muted-foreground" : "border-l-destructive")}>
        <CardContent className="pt-5">
          <div className="flex items-start gap-3">
            {cancelled ? <CircleStop className="mt-0.5 size-5 text-muted-foreground" /> : <XCircle className="mt-0.5 size-5 text-destructive" />}
            <div className="min-w-0 flex-1">
              <h2 className="font-semibold">{cancelled ? "This analysis was cancelled" : "The analysis failed"}</h2>
              {!cancelled && (
                <p className="mt-1 text-sm">
                  <span className="text-muted-foreground">Stage: </span>
                  <span className="font-medium">{stage?.label ?? a.error_stage ?? "unknown"}</span>
                </p>
              )}
              {a.error && <p className="mt-2 rounded-md bg-muted px-3 py-2 text-sm break-words">{a.error}</p>}
              <div className="mt-4 flex flex-wrap gap-2">
                <Button onClick={() => retry.mutate(undefined, { onSuccess: (n) => { rememberAnalysis(n.id); nav(`/a/${n.id}`); } })}
                  disabled={retry.isPending}>
                  {retry.isPending ? <Loader2 className="animate-spin" /> : <RotateCcw />} Retry
                </Button>
                <Button variant="outline" asChild>
                  <Link to={`/new?url=${encodeURIComponent(a.url)}`}>Change settings</Link>
                </Button>
              </div>
              {retry.isError && (
                <Alert variant="error" className="mt-3" icon={<TriangleAlert />}>
                  {errorMessage(retry.error)}
                </Alert>
              )}
            </div>
          </div>
        </CardContent>
      </Card>
      <div className="mt-5 grid gap-5 lg:grid-cols-[minmax(0,22rem)_1fr]">
        <Card>
          <CardHeader title="Stages" />
          <CardContent>
            <Stepper stages={a.stages} />
          </CardContent>
        </Card>
        <LogPanel live={live} defaultOpen />
      </div>
    </div>
  );
}
