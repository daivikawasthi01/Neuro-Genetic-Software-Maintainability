import { BookOpen, FlaskConical, GitCompareArrows, History, Home, Menu, Monitor, Moon, Sun, X } from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router";
import { useTheme, type ThemeChoice } from "@/lib/theme";
import { cn } from "@/lib/utils";
import { ErrorBoundary } from "./ErrorBoundary";

const NAV = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/analyses", label: "Analyses", icon: History },
  { to: "/compare", label: "Compare", icon: GitCompareArrows },
  { to: "/research", label: "Research", icon: FlaskConical },
  { to: "/about", label: "About & FAQ", icon: BookOpen },
];

export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect width="32" height="32" rx="8" fill="var(--primary)" />
      <circle cx="16" cy="16" r="9" fill="none" stroke="#fff" strokeWidth="2" opacity=".55" />
      <circle cx="16" cy="16" r="4.5" fill="none" stroke="#fff" strokeWidth="2" />
      <path d="M16 16 L24 9" stroke="#fec44f" strokeWidth="2.5" strokeLinecap="round" />
      <circle cx="16" cy="16" r="1.8" fill="#fff" />
    </svg>
  );
}

function ThemeToggle() {
  const { theme, setTheme } = useTheme();
  const opts: { v: ThemeChoice; icon: typeof Sun; label: string }[] = [
    { v: "light", icon: Sun, label: "Light" },
    { v: "dark", icon: Moon, label: "Dark" },
    { v: "system", icon: Monitor, label: "System" },
  ];
  return (
    <div role="radiogroup" aria-label="Colour theme" className="inline-flex rounded-lg border bg-card p-0.5">
      {opts.map((o) => (
        <button
          key={o.v}
          type="button"
          role="radio"
          aria-checked={theme === o.v}
          title={o.label}
          onClick={() => setTheme(o.v)}
          className={cn(
            "rounded-md p-1.5 text-muted-foreground hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring cursor-pointer",
            theme === o.v && "bg-muted text-foreground",
          )}
        >
          <o.icon className="size-3.5" aria-hidden />
          <span className="sr-only">{o.label}</span>
        </button>
      ))}
    </div>
  );
}

function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <ul className="space-y-0.5">
      {NAV.map((n) => (
        <li key={n.to}>
          <NavLink
            to={n.to}
            end={n.end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cn(
                "flex items-center gap-2.5 rounded-md px-2.5 py-1.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring",
                isActive && "bg-primary-soft text-primary-soft-foreground hover:bg-primary-soft",
              )
            }
          >
            <n.icon className="size-4" aria-hidden />
            {n.label}
          </NavLink>
        </li>
      ))}
    </ul>
  );
}

export function AppLayout() {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useEffect(() => setOpen(false), [loc.pathname]);

  return (
    <div className="min-h-screen bg-background">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-sm focus:text-primary-foreground"
      >
        Skip to content
      </a>
      {/* desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-56 flex-col border-r bg-sidebar lg:flex" aria-label="Sidebar">
        <NavLink to="/" className="flex items-center gap-2.5 px-4 py-4 focus-visible:outline-2 focus-visible:outline-ring">
          <Logo className="size-7" />
          <span className="text-[15px] font-semibold tracking-tight">ChangeRadar</span>
        </NavLink>
        <nav className="flex-1 px-2" aria-label="Main">
          <NavItems />
        </nav>
        <div className="space-y-3 border-t px-4 py-3">
          <ThemeToggle />
          <p className="text-[11px] leading-snug text-muted-foreground">
            GA + ANN change-proneness, trained per repository. BTech thesis artifact.
          </p>
        </div>
      </aside>
      {/* mobile top bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between border-b bg-background/90 px-4 py-2.5 backdrop-blur lg:hidden">
        <NavLink to="/" className="flex items-center gap-2">
          <Logo className="size-6" />
          <span className="font-semibold">ChangeRadar</span>
        </NavLink>
        <div className="flex items-center gap-2">
          <ThemeToggle />
          <button
            type="button"
            className="rounded-md p-2 hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring"
            aria-expanded={open}
            aria-controls="mobile-nav"
            onClick={() => setOpen((o) => !o)}
          >
            {open ? <X className="size-5" /> : <Menu className="size-5" />}
            <span className="sr-only">Menu</span>
          </button>
        </div>
      </header>
      {open && (
        <nav id="mobile-nav" className="border-b bg-sidebar px-3 py-2 lg:hidden" aria-label="Main">
          <NavItems onNavigate={() => setOpen(false)} />
        </nav>
      )}
      <main id="main" tabIndex={-1} className="lg:pl-56 focus-visible:outline-none">
        <ErrorBoundary key={loc.pathname}>
          <Outlet />
        </ErrorBoundary>
      </main>
    </div>
  );
}
