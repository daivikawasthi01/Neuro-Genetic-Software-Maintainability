import { Check, Copy, FileJson, FileSpreadsheet, FileText, Link2, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { apiUrl } from "@/api/hooks";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { int } from "@/lib/format";
import { useAnalysisCtx } from "./context";

export default function ExportTab() {
  const { analysis: a } = useAnalysisCtx();
  const origin = typeof window !== "undefined" ? window.location.origin : "";
  const shareUrl = `${origin}/a/${a.id}/overview`;
  const badgeUrl = `${origin}${apiUrl(`/analyses/${a.id}/badge.svg`)}`;
  const badgeMd = `[![ChangeRadar](${badgeUrl})](${shareUrl})`;
  const n = a.summary?.n_files;

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card>
        <CardHeader title="Download" description="Everything shown here, for spreadsheets, scripts or a report." />
        <CardContent className="space-y-3">
          <Download icon={FileSpreadsheet} href={apiUrl(`/analyses/${a.id}/export.csv`)} title="Files as CSV"
            text={`One row per file${n ? ` (${int(n)})` : ""}: rank, path, predicted commits, band, last year's count, trend and top driver. Filtered exports are on the Files tab.`} />
          <Download icon={FileJson} href={apiUrl(`/analyses/${a.id}/export.json`)} title="Full results as JSON"
            text="Summary, every file, model card and backtest in one document." />
          <Download icon={FileText} href={apiUrl(`/analyses/${a.id}/export.pdf`)} title="PDF report"
            text="A printable summary: headline numbers, top files, treemap and the model card." />
        </CardContent>
      </Card>
      <div className="space-y-5">
        <Card>
          <CardHeader title="Share" description="Anyone with the link can open these results on this server." />
          <CardContent>
            <CopyField label="Link to this analysis" value={shareUrl} icon={Link2} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader title="README badge" description="Shows how concentrated change is: the share of files expected to hold half of it." />
          <CardContent className="space-y-3">
            <div className="rounded-lg border bg-muted/40 p-4">
              <img src={apiUrl(`/analyses/${a.id}/badge.svg`)} alt="ChangeRadar badge for this repository" height={20} />
            </div>
            <CopyField label="Markdown" value={badgeMd} />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function Download({ icon: Icon, href, title, text }: { icon: LucideIcon; href: string; title: string; text: string }) {
  return (
    <a href={href} download className="flex items-start gap-3 rounded-lg border p-3 transition-colors hover:border-primary/50 hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring">
      <span className="rounded-md bg-primary-soft p-2 text-primary"><Icon className="size-5" aria-hidden /></span>
      <span className="min-w-0">
        <span className="block text-sm font-medium">{title}</span>
        <span className="block text-xs text-muted-foreground">{text}</span>
      </span>
      <span className={buttonVariants({ variant: "ghost", size: "sm", className: "ml-auto shrink-0" })} aria-hidden>Download</span>
    </a>
  );
}

function CopyField({ label, value, icon: Icon }: { label: string; value: string; icon?: LucideIcon }) {
  const [copied, setCopied] = useState(false);
  const id = `copy-${label.replace(/\W+/g, "-").toLowerCase()}`;
  return (
    <div>
      <label htmlFor={id} className="mb-1 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        {Icon && <Icon className="size-3.5" aria-hidden />} {label}
      </label>
      <div className="flex gap-2">
        <input id={id} readOnly value={value} onFocus={(e) => e.currentTarget.select()}
          className="h-9 min-w-0 flex-1 rounded-md border border-input bg-muted/40 px-3 font-mono text-xs focus-visible:outline-2 focus-visible:outline-ring" />
        <Button
          variant="outline"
          size="sm"
          className="h-9"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(value);
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            } catch {
              /* blocked clipboard: the field is selectable */
            }
          }}
        >
          {copied ? <Check /> : <Copy />} {copied ? "Copied" : "Copy"}
        </Button>
      </div>
    </div>
  );
}
