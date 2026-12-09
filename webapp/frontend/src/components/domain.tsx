/** Small domain components reused across pages. */
import {
  AlertCircle,
  CheckCircle2,
  Circle,
  CircleDot,
  CircleMinus,
  Flame,
  Inbox,
  Loader2,
  RotateCcw,
  ShieldCheck,
  TriangleAlert,
  XCircle,
} from "lucide-react";
import type { ReactNode } from "react";
import type { StageInfo, Trust } from "@/api/types";
import { CATEGORY_INFO, type Category } from "@/lib/categories";
import { duration, pct, num, splitCode } from "@/lib/format";
import { BAND_INFO, type Band, TREND_INFO } from "@/lib/risk";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { Tooltip } from "./ui/tooltip";

// --- risk band ---------------------------------------------------------------
const BAND_ICON: Record<Band, typeof Flame> = {
  critical: Flame,
  high: TriangleAlert,
  moderate: CircleDot,
  low: Circle,
};

/** A risk band: always icon + label + colour, readable without colour. */
export function BandBadge({ band, className, compact = false }: { band: Band; className?: string; compact?: boolean }) {
  const info = BAND_INFO[band];
  const Icon = BAND_ICON[band];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-semibold whitespace-nowrap",
        band === "low" && "ring-1 ring-inset ring-black/10 dark:ring-white/15",
        className,
      )}
      style={{ background: info.bg, color: info.fg }}
      title={`${info.label}: ${info.range}`}
    >
      <Icon className="size-3.5 shrink-0" aria-hidden />
      {compact ? <span className="sr-only">{info.label}</span> : info.label}
    </span>
  );
}

export function TrendMark({ trend }: { trend: "up" | "down" | "flat" }) {
  const t = TREND_INFO[trend];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 text-xs",
        trend === "up" && "text-[#b45309] dark:text-[#fbbf24]",
        trend === "down" && "text-[#2563eb] dark:text-[#60a5fa]",
        trend === "flat" && "text-muted-foreground",
      )}
      title={t.hint}
    >
      <span aria-hidden className="text-sm leading-none">
        {t.symbol}
      </span>
      <span className="sr-only">{t.label}: </span>
      <span className="hidden xl:inline">{t.label}</span>
    </span>
  );
}

// --- trust grade -----------------------------------------------------------------
const GRADE_STYLE: Record<string, string> = {
  A: "bg-success-soft text-success ring-success/30",
  B: "bg-primary-soft text-primary-soft-foreground ring-primary/25",
  C: "bg-warning-soft text-warning ring-warning/30",
  D: "bg-destructive-soft text-destructive ring-destructive/30",
};

export function TrustBadge({ trust, size = "sm" }: { trust: Trust | null | undefined; size?: "sm" | "lg" }) {
  if (!trust) return null;
  const content = (
    <div className="space-y-1.5">
      <div className="font-semibold">
        Trust grade {trust.grade} · {trust.label}
      </div>
      <p>{trust.explanation}</p>
      <p className="text-muted-foreground">
        A: Spearman ≥ 0.60 and beats last year's counts by ≥ 2 points in top-20% capture. B: Spearman ≥ 0.45 and
        within 2 points of them. C: Spearman ≥ 0.30. D: weaker. CV-only grades are capped at B.
      </p>
    </div>
  );
  return (
    <Tooltip content={content}>
      <button
        type="button"
        className={cn(
          "inline-flex items-center gap-1.5 rounded-md font-semibold ring-1 ring-inset cursor-help focus-visible:outline-2 focus-visible:outline-ring",
          size === "lg" ? "px-3 py-1.5 text-base" : "px-2 py-0.5 text-xs",
          GRADE_STYLE[trust.grade],
        )}
        aria-label={`Trust grade ${trust.grade}, ${trust.label}. ${trust.explanation}`}
      >
        <ShieldCheck className={size === "lg" ? "size-5" : "size-3.5"} aria-hidden />
        Trust {trust.grade}
        <span className="font-normal opacity-80">
          · {trust.source === "backtest" ? "backtest" : "CV"} ρ {num(trust.spearman)}
        </span>
      </button>
    </Tooltip>
  );
}

// --- feature chips -----------------------------------------------------------------
export function CategoryDot({ category, className }: { category: string; className?: string }) {
  const info = CATEGORY_INFO[category as Category];
  return (
    <span
      aria-hidden
      className={cn("inline-block size-2.5 shrink-0 rounded-full", info?.cls ?? "bg-muted", className)}
    />
  );
}

export function FeatureChip({
  label,
  category,
  muted = false,
  title,
  className,
}: {
  label: string;
  category: string;
  muted?: boolean;
  title?: string;
  className?: string;
}) {
  const info = CATEGORY_INFO[category as Category];
  return (
    <span
      title={title ?? `${info?.name ?? ""} feature`}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium",
        muted ? "border-dashed text-muted-foreground" : "bg-card",
        className,
      )}
      style={muted ? undefined : { borderLeft: `3px solid var(--cat-${category.toLowerCase()})` }}
    >
      <CategoryDot category={category} />
      <span className="sr-only">{info?.name}: </span>
      {label}
    </span>
  );
}

export function CategoryLegend() {
  return (
    <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
      {(Object.keys(CATEGORY_INFO) as Category[]).map((c) => (
        <span key={c} className="inline-flex items-center gap-1.5">
          <CategoryDot category={c} /> {c} · {CATEGORY_INFO[c].name}
        </span>
      ))}
    </div>
  );
}

// --- KPI ----------------------------------------------------------------------------
export function Kpi({
  label,
  value,
  hint,
  icon,
  className,
}: {
  label: ReactNode;
  value: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("rounded-xl border bg-card p-4 shadow-xs", className)}>
      <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground [&_svg]:size-4">
        {icon}
        {label}
      </div>
      <div className="mt-1.5 truncate text-2xl font-semibold tracking-tight tabular">{value}</div>
      {hint && <div className="mt-1 text-xs text-muted-foreground">{hint}</div>}
    </div>
  );
}

// --- text with `code` -------------------------------------------------------------------
export function RichText({ text }: { text: string }) {
  return (
    <>
      {splitCode(text).map((p, i) =>
        p.code ? (
          <code key={i} className="rounded bg-muted px-1 py-0.5 text-[0.85em] break-all">
            {p.text}
          </code>
        ) : (
          <span key={i}>{p.text}</span>
        ),
      )}
    </>
  );
}

// --- states ------------------------------------------------------------------------------
export function EmptyState({
  title,
  children,
  icon,
  action,
  className,
}: {
  title: ReactNode;
  children?: ReactNode;
  icon?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("flex flex-col items-center justify-center rounded-xl border border-dashed px-6 py-12 text-center", className)}>
      <div className="mb-3 rounded-full bg-muted p-3 text-muted-foreground [&_svg]:size-5">{icon ?? <Inbox />}</div>
      <div className="text-sm font-semibold">{title}</div>
      {children && <div className="mt-1 max-w-md text-sm text-muted-foreground">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({
  title = "Something went wrong",
  error,
  onRetry,
  className,
}: {
  title?: ReactNode;
  error: unknown;
  onRetry?: () => void;
  className?: string;
}) {
  const msg = error instanceof Error ? error.message : String(error ?? "");
  return (
    <div role="alert" className={cn("flex flex-col items-center justify-center rounded-xl border border-destructive/30 bg-destructive-soft px-6 py-10 text-center", className)}>
      <AlertCircle className="mb-2 size-6 text-destructive" aria-hidden />
      <div className="text-sm font-semibold text-destructive">{title}</div>
      {msg && <div className="mt-1 max-w-lg text-sm text-foreground/80">{msg}</div>}
      {onRetry && (
        <Button variant="outline" size="sm" className="mt-4" onClick={onRetry}>
          <RotateCcw /> Try again
        </Button>
      )}
    </div>
  );
}

// --- stepper ------------------------------------------------------------------------------
const STAGE_ICON = {
  pending: Circle,
  running: Loader2,
  done: CheckCircle2,
  skipped: CircleMinus,
  failed: XCircle,
} as const;

export function Stepper({ stages }: { stages: StageInfo[] }) {
  return (
    <ol className="relative space-y-0" aria-label="Analysis stages">
      {stages.map((s, i) => {
        const Icon = STAGE_ICON[s.status] ?? Circle;
        const last = i === stages.length - 1;
        return (
          <li key={s.key} className="relative flex gap-3 pb-4" aria-current={s.status === "running" ? "step" : undefined}>
            {!last && (
              <span
                aria-hidden
                className={cn(
                  "absolute left-[11px] top-6 bottom-0 w-px",
                  s.status === "done" || s.status === "skipped" ? "bg-primary/40" : "bg-border",
                )}
              />
            )}
            <span
              className={cn(
                "relative z-10 flex size-6 shrink-0 items-center justify-center rounded-full bg-background",
                s.status === "done" && "text-success",
                s.status === "running" && "text-primary",
                s.status === "failed" && "text-destructive",
                (s.status === "pending" || s.status === "skipped") && "text-muted-foreground",
              )}
            >
              <Icon className={cn("size-5", s.status === "running" && "animate-spin")} aria-hidden />
            </span>
            <div className="min-w-0 flex-1 pt-0.5">
              <div className="flex items-baseline justify-between gap-2">
                <span
                  className={cn(
                    "text-sm font-medium",
                    s.status === "pending" && "text-muted-foreground",
                    s.status === "skipped" && "text-muted-foreground line-through decoration-muted-foreground/40",
                  )}
                >
                  {s.label}
                  <span className="sr-only"> ({s.status})</span>
                </span>
                <span className="shrink-0 text-xs text-muted-foreground tabular">{duration(s.seconds)}</span>
              </div>
              {s.detail && (
                <div
                  className={cn(
                    "mt-0.5 text-xs break-words",
                    s.status === "failed" ? "text-destructive" : "text-muted-foreground",
                  )}
                >
                  {s.detail}
                </div>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

// --- bars ------------------------------------------------------------------------------------
/** Horizontal bar list rendered in HTML: accessible and theme-aware. */
export function BarList({
  rows,
  format = (v) => pct(v),
  color = "var(--primary)",
  onSelect,
}: {
  rows: { name: string; value: number; label?: ReactNode; color?: string; title?: string }[];
  format?: (v: number) => string;
  color?: string;
  onSelect?: (name: string) => void;
}) {
  const max = Math.max(1e-9, ...rows.map((r) => r.value));
  return (
    <ul className="space-y-1.5">
      {rows.map((r) => {
        const inner = (
          <>
            <div className="flex items-baseline justify-between gap-3 text-xs">
              <span className="min-w-0 truncate font-mono" title={r.title ?? r.name}>
                {r.label ?? r.name}
              </span>
              <span className="shrink-0 tabular text-muted-foreground">{format(r.value)}</span>
            </div>
            <div className="mt-1 h-1.5 w-full rounded-full bg-muted">
              <div
                className="h-1.5 rounded-full"
                style={{ width: `${Math.max(1.5, (r.value / max) * 100)}%`, background: r.color ?? color }}
              />
            </div>
          </>
        );
        return (
          <li key={r.name}>
            {onSelect ? (
              <button
                type="button"
                onClick={() => onSelect(r.name)}
                className="w-full rounded-md px-1 py-0.5 text-left hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring cursor-pointer"
              >
                {inner}
              </button>
            ) : (
              <div className="px-1 py-0.5">{inner}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Monthly commit counts as a tiny bar chart (SVG). */
export function Sparkline({ values, labels, height = 44 }: { values: number[]; labels?: string[]; height?: number }) {
  const n = values.length || 1;
  const max = Math.max(1, ...values);
  const w = 100 / n;
  const total = values.reduce((a, b) => a + b, 0);
  return (
    <figure>
      <svg viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" className="w-full" style={{ height }} role="img"
        aria-label={`${total} commits in the last ${n} months`}>
        {values.map((v, i) => {
          const h = (v / max) * (height - 2);
          return (
            <rect key={i} x={i * w + w * 0.12} y={height - h} width={w * 0.76} height={Math.max(v > 0 ? 1.5 : 0.6, h)}
              rx={0.6} fill={v > 0 ? "var(--primary)" : "var(--border)"}>
              <title>{(labels?.[i] ?? `month ${i + 1}`) + ": " + v + " commit" + (v === 1 ? "" : "s")}</title>
            </rect>
          );
        })}
      </svg>
      {labels && labels.length > 1 && (
        <figcaption className="mt-1 flex justify-between text-[10px] text-muted-foreground tabular">
          <span>{labels[0]}</span>
          <span>{labels[labels.length - 1]}</span>
        </figcaption>
      )}
    </figure>
  );
}

/** Where a value sits in the repository: p10-p90 band, median tick and a marker at
 * the file's percentile (positions on the percentile axis). */
export function DistributionBar({ percentile, label }: { percentile: number; label: string }) {
  const p = Math.min(100, Math.max(0, percentile));
  return (
    <div className="relative h-3 w-28" role="img" aria-label={label}>
      <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-muted" />
      <div className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-muted-foreground/25" style={{ left: "10%", width: "80%" }} />
      <div className="absolute top-0 h-3 w-px bg-muted-foreground/60" style={{ left: "50%" }} />
      <div
        className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-primary"
        style={{ left: `${p}%` }}
      />
    </div>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { cls: string; icon: ReactNode; label: string }> = {
    queued: { cls: "bg-muted text-muted-foreground", icon: <Circle />, label: "Queued" },
    running: { cls: "bg-primary-soft text-primary-soft-foreground", icon: <Loader2 className="animate-spin" />, label: "Running" },
    done: { cls: "bg-success-soft text-success", icon: <CheckCircle2 />, label: "Done" },
    failed: { cls: "bg-destructive-soft text-destructive", icon: <XCircle />, label: "Failed" },
    cancelled: { cls: "bg-muted text-muted-foreground", icon: <CircleMinus />, label: "Cancelled" },
  };
  const s = map[status] ?? map.queued;
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-medium [&_svg]:size-3.5", s.cls)}>
      {s.icon}
      {s.label}
    </span>
  );
}

export function PageHeader({ title, description, actions }: { title: ReactNode; description?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-muted-foreground">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}
