import { ExternalLink, FileSpreadsheet, FlaskConical, LayoutDashboard, Map as MapIcon, ShieldCheck, Table2, TimerReset } from "lucide-react";
import { useEffect } from "react";
import { NavLink, Outlet, useParams } from "react-router";
import { useAnalysis } from "@/api/hooks";
import type { AnalysisOut } from "@/api/types";
import { ErrorState, TrustBadge } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { SkeletonRows } from "@/components/ui/skeleton";
import { date, sha7 } from "@/lib/format";
import { rememberAnalysis } from "@/lib/storage";
import { cn } from "@/lib/utils";
import { FileDrawer } from "./FileDrawer";
import { Failed, Progress } from "./Progress";

export default function AnalysisPage() {
  const { id = "" } = useParams();
  const q = useAnalysis(id);

  useEffect(() => {
    if (id && q.data) rememberAnalysis(id);
  }, [id, q.data]);

  if (q.isLoading) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <SkeletonRows rows={10} />
      </div>
    );
  }
  if (q.error || !q.data) {
    return (
      <div className="mx-auto max-w-3xl p-8">
        <ErrorState title="Could not open this analysis" error={q.error} onRetry={() => q.refetch()} />
      </div>
    );
  }
  const a = q.data;
  if (a.status === "queued" || a.status === "running") return <Progress analysis={a} />;
  if (a.status === "failed" || a.status === "cancelled" || !a.has_results) return <Failed analysis={a} />;
  return <Results analysis={a} />;
}

const TABS = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "files", label: "Files", icon: Table2 },
  { key: "map", label: "Map", icon: MapIcon },
  { key: "model", label: "Model", icon: ShieldCheck },
  { key: "backtest", label: "Backtest", icon: TimerReset },
  { key: "export", label: "Export", icon: FileSpreadsheet },
];

function Results({ analysis: a }: { analysis: AnalysisOut }) {
  const s = a.summary;
  return (
    <div>
      <header className="sticky top-[49px] z-20 border-b bg-background/90 backdrop-blur lg:top-0">
        <div className="mx-auto max-w-7xl px-5 pt-4 lg:px-8">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <h1 className="font-mono text-lg font-semibold tracking-tight">
              <a href={a.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 hover:underline">
                {a.owner}/{a.name}
                <ExternalLink className="size-3.5 text-muted-foreground" aria-hidden />
                <span className="sr-only">(opens GitHub)</span>
              </a>
            </h1>
            <span className="text-sm text-muted-foreground tabular">
              @ <span className="font-mono">{sha7(a.commit_sha)}</span> · {date(a.as_of)}
            </span>
            <Badge variant={a.mode === "full" ? "primary" : "default"}>
              {a.mode === "full" ? <FlaskConical /> : null}
              {a.mode === "full" ? "Full (thesis method)" : "Quick"}
            </Badge>
            <Badge variant="outline">{a.window_months}-month window</Badge>
            {a.is_example && <Badge variant="warning">Example</Badge>}
            <div className="ml-auto">
              <TrustBadge trust={s?.trust} />
            </div>
          </div>
          <nav className="-mb-px mt-3 flex gap-1 overflow-x-auto scrollbar-thin" aria-label="Result sections">
            {TABS.map((t) => (
              <NavLink
                key={t.key}
                to={`/a/${a.id}/${t.key}`}
                className={({ isActive }) =>
                  cn(
                    "inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 px-3 pb-2.5 pt-1 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring",
                    isActive ? "border-primary text-foreground" : "border-transparent",
                  )
                }
              >
                <t.icon className="size-4" aria-hidden />
                {t.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <div className="mx-auto max-w-7xl px-5 py-6 lg:px-8">
        <Outlet context={{ analysis: a }} />
      </div>
      <FileDrawer analysis={a} />
    </div>
  );
}
