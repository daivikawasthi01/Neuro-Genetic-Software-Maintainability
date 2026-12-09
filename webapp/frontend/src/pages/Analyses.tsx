import { GitCompareArrows, Plus, Search, Star } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { useAnalyses } from "@/api/hooks";
import type { AnalysisListItem } from "@/api/types";
import { EmptyState, ErrorState, PageHeader, StatusBadge } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { Checkbox, ToggleGroup, ToggleGroupItem } from "@/components/ui/misc";
import { SkeletonRows } from "@/components/ui/skeleton";
import { date, int, relative, sha7 } from "@/lib/format";
import { recentIds } from "@/lib/storage";
import { parseGithubUrl } from "@/lib/url";

/** The server matches owner/name exactly; accept a pasted URL too. */
function normaliseRepo(v: string): string {
  const p = parseGithubUrl(v);
  return p ? `${p.owner}/${p.name}` : v.trim();
}

export default function Analyses() {
  const [sp, setSp] = useSearchParams();
  const nav = useNavigate();
  const scope = sp.get("scope") === "mine" ? "mine" : "all";
  const status = sp.get("status") ?? "";
  const repo = sp.get("repo") ?? "";
  const [repoInput, setRepoInput] = useState(repo);
  const mine = useMemo(() => recentIds(), []);
  const [picked, setPicked] = useState<string[]>([]);

  const set = (k: string, v: string) =>
    setSp((prev) => {
      const n = new URLSearchParams(prev);
      if (v) n.set(k, v);
      else n.delete(k);
      return n;
    }, { replace: true });

  const q = useAnalyses({
    limit: 200,
    status: status || undefined,
    repo: repo || undefined,
    ids: scope === "mine" ? mine : undefined,
  });

  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));

  return (
    <div className="mx-auto max-w-6xl px-5 py-8 lg:px-8">
      <PageHeader
        title="Analyses"
        description="Every analysis on this server. Pick two finished ones to compare them."
        actions={
          <>
            <Button variant="outline" disabled={picked.length !== 2} onClick={() => nav(`/compare?a=${picked[0]}&b=${picked[1]}`)}>
              <GitCompareArrows /> Compare{picked.length ? ` (${picked.length}/2)` : ""}
            </Button>
            <Button asChild>
              <Link to="/"><Plus /> New analysis</Link>
            </Button>
          </>
        }
      />

      <div className="mb-4 flex flex-wrap items-center gap-2">
        <ToggleGroup type="single" value={scope} onValueChange={(v) => v && set("scope", v === "mine" ? "mine" : "")} aria-label="Which analyses">
          <ToggleGroupItem value="all">All on this server</ToggleGroupItem>
          <ToggleGroupItem value="mine">From this browser</ToggleGroupItem>
        </ToggleGroup>
        <form
          className="relative min-w-56 flex-1 sm:max-w-xs"
          onSubmit={(e) => {
            e.preventDefault();
            set("repo", normaliseRepo(repoInput));
          }}
        >
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input type="search" value={repoInput} onChange={(e) => setRepoInput(e.target.value)}
            onBlur={() => set("repo", normaliseRepo(repoInput))} placeholder="owner/name or GitHub URL" aria-label="Filter by repository" className="pl-8" />
        </form>
        <Select aria-label="Status" value={status} onChange={(e) => set("status", e.target.value)}>
          <option value="">Any status</option>
          <option value="done">Done</option>
          <option value="running">Running</option>
          <option value="queued">Queued</option>
          <option value="failed">Failed</option>
          <option value="cancelled">Cancelled</option>
        </Select>
      </div>

      {scope === "mine" && mine.length === 0 ? (
        <EmptyState title="Nothing from this browser yet" action={<Button asChild size="sm"><Link to="/">Start an analysis</Link></Button>}>
          Analyses you start or open are remembered here (in local storage only).
        </EmptyState>
      ) : q.isLoading ? (
        <SkeletonRows rows={8} />
      ) : q.error ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : !q.data?.length ? (
        <EmptyState title="No analyses match" action={<Button asChild size="sm"><Link to="/">Analyse a repository</Link></Button>}>
          Try another filter, or run a new analysis.
        </EmptyState>
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto scrollbar-thin">
            <table className="w-full text-sm tabular">
              <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                <tr>
                  <th scope="col" className="w-10 px-3 py-2"><span className="sr-only">Pick to compare</span></th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Repository</th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Status</th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Mode</th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Snapshot</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Files</th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Trust</th>
                  <th scope="col" className="px-3 py-2 text-left font-medium">Started</th>
                </tr>
              </thead>
              <tbody>
                {q.data.map((a) => (
                  <Row key={a.id} a={a} picked={picked.includes(a.id)} onPick={() => toggle(a.id)} />
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

function Row({ a, picked, onPick }: { a: AnalysisListItem; picked: boolean; onPick: () => void }) {
  return (
    <tr className="border-b last:border-0 hover:bg-accent/50">
      <td className="px-3 py-2">
        <Checkbox checked={picked} onCheckedChange={onPick} disabled={a.status !== "done"}
          aria-label={`Pick ${a.owner}/${a.name} to compare`} />
      </td>
      <td className="px-3 py-2">
        <Link to={`/a/${a.id}`} className="inline-flex items-center gap-1.5 font-mono font-medium hover:underline focus-visible:outline-2 focus-visible:outline-ring rounded">
          {a.owner}/{a.name}
          {a.is_example && <Star className="size-3.5 text-warning" aria-label="Example" />}
        </Link>
        {a.language && <div className="text-xs text-muted-foreground">{a.language}</div>}
      </td>
      <td className="px-3 py-2">
        <StatusBadge status={a.status} />
        {a.status === "running" && <span className="ml-2 text-xs text-muted-foreground">{Math.round(a.progress * 100)}%</span>}
      </td>
      <td className="px-3 py-2 text-xs">
        {a.mode === "full" ? "Full" : "Quick"} · {a.window_months} mo
      </td>
      <td className="px-3 py-2 text-xs">
        <span className="font-mono">{sha7(a.commit_sha)}</span>
        <div className="text-muted-foreground">{date(a.as_of)}</div>
      </td>
      <td className="px-3 py-2 text-right">{int(a.n_files)}</td>
      <td className="px-3 py-2">{a.trust_grade ? <Badge variant="outline">{a.trust_grade}</Badge> : <span className="text-muted-foreground">–</span>}</td>
      <td className="px-3 py-2 text-xs text-muted-foreground" title={a.created_at}>{relative(a.created_at)}</td>
    </tr>
  );
}
