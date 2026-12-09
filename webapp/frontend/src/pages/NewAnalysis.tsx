import {
  ArrowRight,
  CalendarClock,
  CheckCircle2,
  Clock,
  ExternalLink,
  GitBranch,
  HardDrive,
  Info,
  Loader2,
  Search,
  Star,
  TriangleAlert,
  XCircle,
} from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { errorMessage } from "@/api/client";
import { useCreateAnalysis, usePreflight } from "@/api/hooks";
import type { PreflightResponse } from "@/api/types";
import { PageHeader } from "@/components/domain";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Input, Label, Select } from "@/components/ui/input";
import { Alert, Collapsible, ToggleGroup, ToggleGroupItem } from "@/components/ui/misc";
import { Skeleton } from "@/components/ui/skeleton";
import { date, duration, int, sha7 } from "@/lib/format";
import { rememberAnalysis } from "@/lib/storage";
import { advancedSchema, githubUrlSchema } from "@/lib/url";
import { cn } from "@/lib/utils";

const SUPPORTED = new Set(["Python", "Java", "TypeScript", "C#"]);
const LANG_COLORS = ["#4f46e5", "#0ea5e9", "#14b8a6", "#a855f7", "#f59e0b", "#64748b", "#ec4899", "#84cc16"];

export default function NewAnalysis() {
  const [sp] = useSearchParams();
  const nav = useNavigate();
  const [url, setUrl] = useState(sp.get("url") ?? "");
  const [urlError, setUrlError] = useState<string | null>(null);
  const [mode, setMode] = useState<"quick" | "full">(sp.get("mode") === "full" ? "full" : "quick");
  const [windowMonths, setWindowMonths] = useState<6 | 12 | 24>(
    ([6, 12, 24] as const).find((w) => String(w) === sp.get("window")) ?? 12,
  );
  const [branch, setBranch] = useState("");
  const [adv, setAdv] = useState({ ga_population: "10", ga_generations: "8", seed: "42", as_of: "" });
  const [advErrors, setAdvErrors] = useState<Record<string, string>>({});
  const preflight = usePreflight();
  const create = useCreateAnalysis();
  const checkedUrl = useRef<string | null>(null);

  function runPreflight(u: string, w = windowMonths, b?: string) {
    const r = githubUrlSchema.safeParse(u);
    if (!r.success) {
      setUrlError(r.error.issues[0]?.message ?? "Invalid URL");
      return;
    }
    setUrlError(null);
    checkedUrl.current = r.data;
    preflight.mutate(
      { url: r.data, branch: b || null, window_months: w },
      { onSuccess: (p) => setBranch((cur) => cur || p.branch) },
    );
  }

  // auto-check when arriving from the home page
  useEffect(() => {
    if (url) runPreflight(url);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function onCheck(e: FormEvent) {
    e.preventDefault();
    setBranch("");
    runPreflight(url, windowMonths, "");
  }

  function changeWindow(w: 6 | 12 | 24) {
    setWindowMonths(w);
    if (preflight.data && checkedUrl.current) runPreflight(checkedUrl.current, w, branch);
  }

  function start() {
    const p = preflight.data;
    if (!p) return;
    const r = advancedSchema.safeParse(adv);
    if (!r.success) {
      const errs: Record<string, string> = {};
      for (const i of r.error.issues) errs[String(i.path[0])] = i.message;
      setAdvErrors(errs);
      return;
    }
    setAdvErrors({});
    create.mutate(
      {
        url: p.url,
        branch: branch || p.branch,
        window_months: windowMonths,
        mode,
        ga_population: r.data.ga_population,
        ga_generations: r.data.ga_generations,
        seed: r.data.seed,
        as_of: r.data.as_of || null,
        force: false,
      },
      {
        onSuccess: (a) => {
          rememberAnalysis(a.id);
          nav(`/a/${a.id}`);
        },
      },
    );
  }

  const p = preflight.data;
  const urlChanged = p && checkedUrl.current && githubUrlSchema.safeParse(url).data !== checkedUrl.current;

  return (
    <div className="mx-auto max-w-5xl px-5 py-8 lg:px-8">
      <PageHeader
        title="New analysis"
        description="ChangeRadar checks the repository through the GitHub API before cloning anything."
      />
      <form onSubmit={onCheck} noValidate className="flex flex-col gap-2 sm:flex-row">
        <label htmlFor="url" className="sr-only">
          GitHub repository URL
        </label>
        <Input
          id="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://github.com/owner/repo"
          className="h-11 flex-1"
          aria-invalid={!!urlError}
          aria-describedby={urlError ? "url-error" : "url-hint"}
          autoComplete="off"
          spellCheck={false}
        />
        <Button type="submit" variant={p && !urlChanged ? "outline" : "default"} className="h-11" disabled={preflight.isPending}>
          {preflight.isPending ? <Loader2 className="animate-spin" /> : <Search />} Check repository
        </Button>
      </form>
      {urlError ? (
        <p id="url-error" className="mt-2 text-sm text-destructive">
          {urlError}
        </p>
      ) : (
        <p id="url-hint" className="mt-2 text-xs text-muted-foreground">
          Only https://github.com/&lt;owner&gt;/&lt;repo&gt;. Supported: Python, Java, TypeScript (.ts/.tsx), C#. Plain
          JavaScript (.js) is not analysed.
        </p>
      )}

      <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_22rem]">
        <div className="space-y-4">
          {preflight.isPending && <Skeleton className="h-64" />}
          {preflight.isError && (
            <Alert variant="error" title="Pre-flight check failed" icon={<XCircle />}>
              {errorMessage(preflight.error)}
            </Alert>
          )}
          {p && !preflight.isPending && <PreflightCard p={p} />}
          {!p && !preflight.isPending && !preflight.isError && (
            <Card className="p-6 text-sm text-muted-foreground">
              Paste a repository URL and press <strong>Check repository</strong>. You will see its size, languages,
              age and whether a backtest is possible before anything runs.
            </Card>
          )}
        </div>

        <Card className="h-fit">
          <CardHeader title="Options" />
          <CardContent className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="branch">Branch</Label>
              <Input
                id="branch"
                value={branch}
                onChange={(e) => setBranch(e.target.value)}
                placeholder={p?.default_branch ?? "default branch"}
                onBlur={() => {
                  if (p && branch && branch !== p.branch && checkedUrl.current) runPreflight(checkedUrl.current, windowMonths, branch);
                }}
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="window">Prediction window</Label>
              <Select
                id="window"
                value={windowMonths}
                onChange={(e) => changeWindow(Number(e.target.value) as 6 | 12 | 24)}
                className="w-full"
              >
                <option value={6}>6 months</option>
                <option value={12}>12 months (thesis default)</option>
                <option value={24}>24 months</option>
              </Select>
            </div>
            <div className="space-y-1.5">
              <span className="text-xs font-medium text-muted-foreground" id="mode-l">
                Mode
              </span>
              <ToggleGroup
                type="single"
                value={mode}
                onValueChange={(v) => v && setMode(v as "quick" | "full")}
                aria-labelledby="mode-l"
                className="flex w-full"
              >
                <ToggleGroupItem value="quick" className="flex-1">
                  Quick
                </ToggleGroupItem>
                <ToggleGroupItem value="full" className="flex-1">
                  Full (thesis)
                </ToggleGroupItem>
              </ToggleGroup>
              <p className="text-xs text-muted-foreground">
                {mode === "quick"
                  ? "Correlation filter + screening to 8 features, default hyperparameters, 3-network ensemble."
                  : "Screening to 14 features, the robust GA, Optuna tuning (10 trials) and a 5-network ensemble: the thesis method."}
              </p>
            </div>
            <Collapsible title="Advanced">
              <div className="grid grid-cols-2 gap-3">
                <NumField label="GA population" id="pop" value={adv.ga_population} error={advErrors.ga_population}
                  disabled={mode === "quick"} onChange={(v) => setAdv({ ...adv, ga_population: v })} />
                <NumField label="GA generations" id="gens" value={adv.ga_generations} error={advErrors.ga_generations}
                  disabled={mode === "quick"} onChange={(v) => setAdv({ ...adv, ga_generations: v })} />
                <NumField label="Seed" id="seed" value={adv.seed} error={advErrors.seed}
                  onChange={(v) => setAdv({ ...adv, seed: v })} />
                <div className="space-y-1">
                  <Label htmlFor="asof">Analyse as of</Label>
                  <Input id="asof" type="date" value={adv.as_of} onChange={(e) => setAdv({ ...adv, as_of: e.target.value })}
                    aria-invalid={!!advErrors.as_of} />
                  {advErrors.as_of && <p className="text-xs text-destructive">{advErrors.as_of}</p>}
                </div>
              </div>
              <p className="mt-2 text-xs text-muted-foreground">
                GA settings apply to Full mode. "As of" analyses the last commit before that date, which lets you
                compare the same repository at two dates.
              </p>
            </Collapsible>

            <div className="rounded-lg bg-muted px-3 py-2.5 text-sm">
              <div className="flex items-center gap-2">
                <Clock className="size-4 text-muted-foreground" aria-hidden />
                <span className="text-muted-foreground">Estimated runtime</span>
                <span className="ml-auto font-medium tabular">
                  {p ? "≈ " + duration(p.estimate_seconds[mode] ?? 0) : "–"}
                </span>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">A rough guide; it depends on history size and CPU.</p>
            </div>

            {p?.cached_analysis_id && mode === "quick" && windowMonths === 12 && (
              <Alert variant="success" icon={<CheckCircle2 />} title="Already analysed">
                This commit was analysed with these settings.{" "}
                <Link to={`/a/${p.cached_analysis_id}`} className="font-medium underline">
                  Open the existing result
                </Link>
              </Alert>
            )}
            {create.isError && (
              <Alert variant="error" icon={<XCircle />} title="Could not start">
                {errorMessage(create.error)}
              </Alert>
            )}
            <Button className="w-full" size="lg" disabled={!p || !p.ok || !!urlChanged || create.isPending} onClick={start}>
              {create.isPending ? <Loader2 className="animate-spin" /> : null}
              Start analysis <ArrowRight />
            </Button>
            {p && !p.ok && <p className="text-xs text-destructive">Fix the problems listed on the left first.</p>}
            {urlChanged && <p className="text-xs text-warning">The URL changed: check the repository again.</p>}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function NumField({
  label,
  id,
  value,
  onChange,
  error,
  disabled,
}: {
  label: string;
  id: string;
  value: string;
  onChange: (v: string) => void;
  error?: string;
  disabled?: boolean;
}) {
  return (
    <div className="space-y-1">
      <Label htmlFor={id}>{label}</Label>
      <Input id={id} inputMode="numeric" value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}
        aria-invalid={!!error} />
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  );
}

function PreflightCard({ p }: { p: PreflightResponse }) {
  const langs = Object.entries(p.languages);
  return (
    <Card>
      <CardHeader
        title={
          <a href={p.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 font-mono hover:underline">
            {p.owner}/{p.name} <ExternalLink className="size-3.5" aria-hidden />
            <span className="sr-only">(opens GitHub)</span>
          </a>
        }
        description={p.description ?? undefined}
        action={
          p.ok ? (
            <Badge variant="success">
              <CheckCircle2 /> Supported
            </Badge>
          ) : (
            <Badge variant="destructive">
              <XCircle /> Not supported
            </Badge>
          )
        }
      />
      <CardContent className="space-y-4">
        <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
          <Fact icon={<GitBranch />} label="Branch" value={`${p.branch} @ ${sha7(p.head_sha)}`} />
          <Fact icon={<CalendarClock />} label="Last commit" value={date(p.head_date)} />
          <Fact icon={<HardDrive />} label="Size" value={`${p.size_mb} MB`} />
          <Fact icon={<Clock />} label="Age" value={p.age_months != null ? `${Math.round(p.age_months)} months` : "–"} />
          <Fact icon={<Star />} label="Stars" value={int(p.stars ?? null)} />
          <Fact icon={<Info />} label="Source files (est.)" value={"≈ " + int(p.estimated_files)} />
        </dl>
        <div>
          <div className="mb-1.5 flex items-center justify-between text-xs text-muted-foreground">
            <span>Languages</span>
            <span>{Math.round(p.supported_share * 100)}% supported</span>
          </div>
          <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-muted" role="img"
            aria-label={langs.map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(", ")}>
            {langs.map(([k, v], i) => (
              <div key={k} style={{ width: `${v * 100}%`, background: LANG_COLORS[i % LANG_COLORS.length] }}
                className={cn(!SUPPORTED.has(k) && "opacity-35")} title={`${k} ${Math.round(v * 100)}%`} />
            ))}
          </div>
          <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {langs.map(([k, v], i) => (
              <li key={k} className="inline-flex items-center gap-1.5">
                <span className="size-2 rounded-full" style={{ background: LANG_COLORS[i % LANG_COLORS.length] }} />
                <span className={cn(!SUPPORTED.has(k) && "text-muted-foreground")}>
                  {k} {Math.round(v * 100)}%
                </span>
                {SUPPORTED.has(k) ? (
                  <CheckCircle2 className="size-3 text-success" aria-label="supported" />
                ) : k === "JavaScript" ? (
                  <span className="text-muted-foreground">(not analysed)</span>
                ) : null}
              </li>
            ))}
          </ul>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <Badge variant={p.backtest_possible ? "success" : "outline"}>
            {p.backtest_possible ? <CheckCircle2 /> : <TriangleAlert />}
            Backtest {p.backtest_possible ? "possible" : "not possible"}
          </Badge>
          <Badge variant="outline">Window {p.window_months} months</Badge>
        </div>
        {p.errors.length > 0 && (
          <Alert variant="error" icon={<XCircle />} title="Cannot analyse this repository">
            <ul className="list-disc space-y-0.5 pl-4">
              {p.errors.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          </Alert>
        )}
        {p.warnings.length > 0 && (
          <Alert variant="warning" icon={<TriangleAlert />} title="Heads up">
            <ul className="list-disc space-y-0.5 pl-4">
              {p.warnings.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          </Alert>
        )}
      </CardContent>
    </Card>
  );
}

function Fact({ icon, label, value }: { icon: React.ReactNode; label: string; value: string }) {
  return (
    <div className="rounded-lg border px-3 py-2">
      <dt className="flex items-center gap-1.5 text-xs text-muted-foreground [&_svg]:size-3.5">
        {icon}
        {label}
      </dt>
      <dd className="mt-0.5 truncate font-medium tabular" title={value}>
        {value}
      </dd>
    </div>
  );
}
