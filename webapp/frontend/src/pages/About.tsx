import { AlertTriangle, BookMarked, Brain, Code2, Lock, Radar, ScanSearch } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { useFeatures } from "@/api/hooks";
import { BandBadge, CategoryDot, ErrorState, PageHeader } from "@/components/domain";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Collapsible } from "@/components/ui/misc";
import { SkeletonRows } from "@/components/ui/skeleton";
import { CATEGORIES, CATEGORY_INFO } from "@/lib/categories";
import { BANDS, BAND_INFO } from "@/lib/risk";

const LANGUAGES = ["Python", "Java", "TypeScript", "C#"];

const FAQ: { q: string; a: string }[] = [
  {
    q: "What exactly is predicted?",
    a: "For every source file, how many commits will touch it in the next 6, 12 or 24 months (you pick the window). Files are then ranked and put into four risk bands by rank.",
  },
  {
    q: "Why are numbers shown with ≈?",
    a: "They are estimates from a model, not counts. The ranking is usually more reliable than the exact number; the backtest tab shows how well the ranking held up on this repository.",
  },
  {
    q: "What is the difference between Quick and Full mode?",
    a: "Quick trains the neural-network ensemble on every feature that survives the correlation filter. Full runs the thesis method: screening, then a genetic algorithm that searches for the best small feature subset, then the ensemble on that subset. Full takes longer and is not always more accurate.",
  },
  {
    q: "What does the trust grade mean?",
    a: "It summarises how well the model ranked files in an out-of-time backtest (or in cross-validation when the repository is too young), compared with simply expecting each file to change as much as last year. A and B are useful; C and D mean treat the ranking as a rough hint.",
  },
  {
    q: "Does ChangeRadar run my code?",
    a: "No. Repository code is only parsed (syntax trees and text), never executed, built or installed.",
  },
  {
    q: "Can I analyse a private repository?",
    a: "Only if the server operator has configured a GitHub token with access. The token is read from the environment and never shown or stored by the web app.",
  },
  {
    q: "Why is the backtest missing?",
    a: "The backtest trains on the repository as it was one window ago and checks against what really happened since. That needs about two windows of history; younger repositories get a cross-validation grade instead.",
  },
];

export default function About() {
  return (
    <div className="mx-auto max-w-5xl px-5 py-8 lg:px-8">
      <PageHeader
        title="About ChangeRadar"
        description="ChangeRadar predicts which files of a GitHub repository will change most in the coming months, and explains why, so reviews, tests and refactoring go where the work will be."
        actions={<Button asChild><Link to="/"><Radar /> Analyse a repository</Link></Button>}
      />

      <div className="space-y-6">
        <div className="grid gap-4 md:grid-cols-3">
          <Step icon={<ScanSearch />} title="Mine" text="Clone the repository at a fixed date, parse every supported file and read its git history. Code is parsed, never run." />
          <Step icon={<Brain />} title="Learn" text="Train a small neural-network ensemble on the repository's own past: each file's metrics a window ago against the commits that followed." />
          <Step icon={<Radar />} title="Predict & explain" text="Score every file as of today, rank them, and explain each prediction with Shapley values. A backtest shows how well this worked before." />
        </div>

        <Card>
          <CardHeader title="Risk bands" description="Bands come from rank, so every repository has the same share of files in each band." />
          <CardContent>
            <ul className="grid gap-2 sm:grid-cols-2">
              {BANDS.map((b) => (
                <li key={b} className="flex items-center gap-3 text-sm">
                  <BandBadge band={b} />
                  <span className="text-muted-foreground">{BAND_INFO[b].range}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        <FeaturesCard />

        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <CardHeader title={<span className="inline-flex items-center gap-2"><Code2 className="size-4 text-primary" aria-hidden />Supported languages</span>} />
            <CardContent>
              <div className="flex flex-wrap gap-2">
                {LANGUAGES.map((l) => <span key={l} className="rounded-md border bg-card px-2 py-1 text-sm font-medium">{l}</span>)}
              </div>
              <p className="mt-3 text-sm text-muted-foreground">
                Other files in the repository are ignored. Tests, docs, examples, vendored code, build output and files at the repository root are left out.
              </p>
            </CardContent>
          </Card>
          <Card>
            <CardHeader title={<span className="inline-flex items-center gap-2"><Lock className="size-4 text-primary" aria-hidden />Privacy</span>} />
            <CardContent className="space-y-2 text-sm text-muted-foreground">
              <p>Only the repository you enter is fetched from GitHub. Results are stored on this server so links keep working; anyone with a link can view them.</p>
              <p>"From this browser" lists and saved views live in your browser's local storage and are never sent anywhere. No analytics, no third-party fonts or scripts.</p>
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader title={<span className="inline-flex items-center gap-2"><AlertTriangle className="size-4 text-warning" aria-hidden />Limitations</span>} />
          <CardContent>
            <ul className="list-disc space-y-1.5 pl-5 text-sm">
              <li>Predictions are learned from one repository's own past: a big rewrite, a new team or a new roadmap can make the past a poor guide.</li>
              <li>Commit counts measure activity, not defects or effort. A file that changes a lot may be healthy.</li>
              <li>Explanations describe what the model relies on, not what causes change.</li>
              <li>Small repositories give the model little to learn from; check the trust grade before acting on the ranking.</li>
              <li>In the thesis experiments the genetic algorithm did not reliably beat simpler feature choices; see the <Link to="/research" className="underline">research page</Link>.</li>
            </ul>
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Frequently asked questions" />
          <CardContent className="space-y-2">
            {FAQ.map((f) => (
              <Collapsible key={f.q} title={f.q} className="rounded-lg border px-3 py-1.5">
                <p className="pb-2 pl-6 text-sm text-muted-foreground">{f.a}</p>
              </Collapsible>
            ))}
          </CardContent>
        </Card>

        <Citation />
      </div>
    </div>
  );
}

function Step({ icon, title, text }: { icon: React.ReactNode; title: string; text: string }) {
  return (
    <Card className="p-5">
      <div className="mb-3 inline-flex rounded-lg bg-primary-soft p-2 text-primary [&_svg]:size-5">{icon}</div>
      <h2 className="font-semibold">{title}</h2>
      <p className="mt-1 text-sm text-muted-foreground">{text}</p>
    </Card>
  );
}

function FeaturesCard() {
  const q = useFeatures();
  return (
    <Card>
      <CardHeader title="The 19 metrics" description="Every file is described by the same metrics in three categories." />
      <CardContent>
        {q.isLoading ? (
          <SkeletonRows rows={6} />
        ) : q.error || !q.data ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : (
          <div className="grid gap-5 md:grid-cols-3">
            {CATEGORIES.map((cat) => {
              const feats = q.data.filter((f) => f.category === cat);
              return (
                <section key={cat} aria-labelledby={`cat-${cat}`}>
                  <h3 id={`cat-${cat}`} className="mb-2 flex items-center gap-2 text-sm font-semibold">
                    <CategoryDot category={cat} /> {cat} · {CATEGORY_INFO[cat].name} <span className="font-normal text-muted-foreground">({feats.length})</span>
                  </h3>
                  <dl className="space-y-2">
                    {feats.map((f) => (
                      <div key={f.name}>
                        <dt className="text-sm font-medium">{f.label}</dt>
                        <dd className="text-xs text-muted-foreground">{f.description}</dd>
                      </div>
                    ))}
                  </dl>
                </section>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

const BIBTEX = `@thesis{changeradar,
  title  = {TODO: replace with the thesis title},
  author = {TODO: replace with the authors},
  type   = {B.Tech. project},
  year   = {2026},
  note   = {ChangeRadar}
}`;

function Citation() {
  const [copied, setCopied] = useState(false);
  return (
    <Card>
      <CardHeader
        title={<span className="inline-flex items-center gap-2"><BookMarked className="size-4 text-primary" aria-hidden />Citation</span>}
        description="If you use ChangeRadar or its results in your work, please cite the project."
        action={
          <Button
            size="sm"
            variant="outline"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(BIBTEX);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              } catch {
                /* clipboard blocked */
              }
            }}
          >
            {copied ? "Copied" : "Copy BibTeX"}
          </Button>
        }
      />
      <CardContent>
        <pre className="overflow-x-auto rounded-lg bg-muted p-3 font-mono text-xs scrollbar-thin">{BIBTEX}</pre>
      </CardContent>
    </Card>
  );
}
