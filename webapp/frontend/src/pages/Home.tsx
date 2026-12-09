import { ArrowRight, Brain, GitBranch, History, Lightbulb, Sparkles, Star } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { useAnalyses, useExamples } from "@/api/hooks";
import type { AnalysisListItem } from "@/api/types";
import { EmptyState, ErrorState, StatusBadge } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { int, relative, sha7 } from "@/lib/format";
import { recentIds } from "@/lib/storage";
import { githubUrlSchema } from "@/lib/url";

export default function Home() {
  const nav = useNavigate();
  const [url, setUrl] = useState("");
  const [mode, setMode] = useState<"quick" | "full">("quick");
  const [windowMonths, setWindowMonths] = useState("12");
  const [error, setError] = useState<string | null>(null);

  function submit(e: FormEvent) {
    e.preventDefault();
    const r = githubUrlSchema.safeParse(url);
    if (!r.success) {
      setError(r.error.issues[0]?.message ?? "Invalid URL");
      return;
    }
    setError(null);
    nav(`/new?url=${encodeURIComponent(r.data)}&mode=${mode}&window=${windowMonths}`);
  }

  return (
    <div className="mx-auto max-w-6xl px-5 py-10 lg:px-8">
      <section className="mx-auto max-w-3xl text-center">
        <Badge variant="primary" className="mb-4">
          <Sparkles /> GA + ANN, trained on each repository's own history
        </Badge>
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Which files will need the most work next year?</h1>
        <p className="mx-auto mt-3 max-w-2xl text-muted-foreground">
          Paste a public GitHub repository. ChangeRadar learns from its past, predicts how many commits each file
          will attract over the next 12 months, explains why, and shows how far to trust it.
        </p>
        <form onSubmit={submit} className="mt-7 text-left" noValidate>
          <div className="flex flex-col gap-2 sm:flex-row">
            <label htmlFor="hero-url" className="sr-only">
              GitHub repository URL
            </label>
            <Input
              id="hero-url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://github.com/owner/repo"
              className="h-12 flex-1 text-base"
              aria-invalid={!!error}
              aria-describedby={error ? "hero-url-error" : undefined}
              autoComplete="off"
              spellCheck={false}
            />
            <Button type="submit" size="lg" className="h-12">
              Analyse <ArrowRight />
            </Button>
          </div>
          {error && (
            <p id="hero-url-error" className="mt-2 text-sm text-destructive">
              {error}
            </p>
          )}
          <div className="mt-3 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-sm">
            <div className="flex items-center gap-2">
              <span className="text-muted-foreground" id="mode-label">
                Mode
              </span>
              <ToggleGroup
                type="single"
                value={mode}
                onValueChange={(v) => v && setMode(v as "quick" | "full")}
                aria-labelledby="mode-label"
              >
                <ToggleGroupItem value="quick">Quick</ToggleGroupItem>
                <ToggleGroupItem value="full">Full (thesis method)</ToggleGroupItem>
              </ToggleGroup>
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="hero-window" className="text-muted-foreground">
                Window
              </label>
              <Select id="hero-window" value={windowMonths} onChange={(e) => setWindowMonths(e.target.value)} className="h-8">
                <option value="6">6 months</option>
                <option value="12">12 months</option>
                <option value="24">24 months</option>
              </Select>
            </div>
          </div>
          <p className="mt-3 text-center text-xs text-muted-foreground">
            Python, Java, TypeScript (.ts/.tsx) and C#. Plain JavaScript is not analysed. Public repositories only;
            code is parsed, never executed.
          </p>
        </form>
      </section>

      <Examples />
      <HowItWorks />
      <Recent />
    </div>
  );
}

function Examples() {
  const { data, isLoading, error, refetch } = useExamples();
  return (
    <section className="mt-14" aria-labelledby="examples-h">
      <div className="mb-3 flex items-end justify-between">
        <div>
          <h2 id="examples-h" className="text-lg font-semibold">
            Try an example
          </h2>
          <p className="text-sm text-muted-foreground">Repositories from the thesis. Pre-computed ones open instantly.</p>
        </div>
      </div>
      {isLoading ? (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
      ) : error ? (
        <ErrorState error={error} onRetry={() => refetch()} title="Could not load the examples" />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {data?.map((ex) => {
            const ready = !!ex.analysis_id;
            const to = ready ? `/a/${ex.analysis_id}/overview` : `/new?url=${encodeURIComponent(ex.url)}`;
            return (
              <Link
                key={ex.url}
                to={to}
                className="group rounded-xl border bg-card p-4 shadow-xs transition-colors hover:border-primary/50 focus-visible:outline-2 focus-visible:outline-ring"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate font-mono text-sm font-medium">
                      {ex.owner}/<span className="text-primary">{ex.name}</span>
                    </div>
                    <div className="mt-0.5 text-xs text-muted-foreground">{ex.language}</div>
                  </div>
                  {ready ? (
                    <Badge variant="success">
                      Ready{ex.trust_grade ? ` · Trust ${ex.trust_grade}` : ""}
                    </Badge>
                  ) : (
                    <Badge variant="outline">Run it</Badge>
                  )}
                </div>
                <p className="mt-2 line-clamp-2 text-sm text-muted-foreground">{ex.blurb}</p>
                <div className="mt-3 flex items-center gap-1 text-xs font-medium text-primary">
                  {ready ? `Open result${ex.n_files ? ` · ${int(ex.n_files)} files` : ""}` : "Check and start"}
                  <ArrowRight className="size-3.5 transition-transform group-hover:translate-x-0.5" />
                </div>
              </Link>
            );
          })}
        </div>
      )}
    </section>
  );
}

function HowItWorks() {
  const steps = [
    {
      icon: History,
      title: "Learn from the past",
      text: "Mine 19 metrics for every file as they were 12 months ago, and count the commits each file actually received since. A genetic algorithm picks the features that matter for this repository.",
    },
    {
      icon: Brain,
      title: "Predict next year",
      text: "An ensemble of neural networks, trained with honest early stopping, reads today's metrics and predicts each file's commits over the next 12 months.",
    },
    {
      icon: Lightbulb,
      title: "Explain and check",
      text: "Exact Shapley values show why each file is risky. A backtest from a year earlier shows how well the method would have done, next to last year's commit counts.",
    },
  ];
  return (
    <section className="mt-14" aria-labelledby="how-h">
      <h2 id="how-h" className="mb-3 text-lg font-semibold">
        How it works
      </h2>
      <ol className="grid gap-3 md:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s.title} className="rounded-xl border bg-card p-5 shadow-xs">
            <div className="flex items-center gap-3">
              <span className="flex size-9 items-center justify-center rounded-lg bg-primary-soft text-primary-soft-foreground">
                <s.icon className="size-5" aria-hidden />
              </span>
              <span className="text-xs font-semibold text-muted-foreground">Step {i + 1}</span>
            </div>
            <h3 className="mt-3 font-semibold">{s.title}</h3>
            <p className="mt-1 text-sm text-muted-foreground">{s.text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

function AnalysisRow({ a }: { a: AnalysisListItem }) {
  return (
    <li>
      <Link
        to={`/a/${a.id}`}
        className="flex items-center justify-between gap-3 rounded-lg px-3 py-2.5 hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring"
      >
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <GitBranch className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
            <span className="truncate font-mono text-sm">
              {a.owner}/{a.name}
            </span>
            {a.is_example && (
              <Star className="size-3.5 shrink-0 text-warning" aria-label="Example" />
            )}
          </div>
          <div className="mt-0.5 text-xs text-muted-foreground">
            {a.mode === "full" ? "Full" : "Quick"} · {a.window_months} months · {sha7(a.commit_sha)} ·{" "}
            {relative(a.created_at)}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {a.trust_grade && <Badge variant="outline">Trust {a.trust_grade}</Badge>}
          <StatusBadge status={a.status} />
        </div>
      </Link>
    </li>
  );
}

function Recent() {
  const mine = recentIds();
  const server = useAnalyses({ limit: 8 });
  const local = useAnalyses({ ids: mine.slice(0, 12), limit: 12 });
  return (
    <section className="mt-14 grid gap-4 lg:grid-cols-2" aria-label="Recent analyses">
      <Card className="p-4">
        <h2 className="mb-2 px-1 text-sm font-semibold">From this browser</h2>
        {mine.length === 0 ? (
          <EmptyState title="Nothing yet" className="py-8">
            Analyses you start or open appear here.
          </EmptyState>
        ) : local.isLoading ? (
          <Skeleton className="h-40" />
        ) : local.error ? (
          <ErrorState error={local.error} />
        ) : (
          <ul>{local.data?.map((a) => <AnalysisRow key={a.id} a={a} />)}</ul>
        )}
      </Card>
      <Card className="p-4">
        <div className="mb-2 flex items-center justify-between px-1">
          <h2 className="text-sm font-semibold">Recent on this server</h2>
          <Link to="/analyses" className="text-xs font-medium text-primary hover:underline">
            View all
          </Link>
        </div>
        {server.isLoading ? (
          <Skeleton className="h-40" />
        ) : server.error ? (
          <ErrorState error={server.error} onRetry={() => server.refetch()} />
        ) : !server.data?.length ? (
          <EmptyState title="No analyses yet" className="py-8">
            Paste a URL above to run the first one.
          </EmptyState>
        ) : (
          <ul>{server.data.map((a) => <AnalysisRow key={a.id} a={a} />)}</ul>
        )}
      </Card>
    </section>
  );
}

export { AnalysisRow };
