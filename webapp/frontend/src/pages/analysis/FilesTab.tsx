import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
  type RowSelectionState,
  type Table,
  type VisibilityState,
} from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Bookmark,
  Columns3,
  Download,
  FilterX,
  Search,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { qs } from "@/api/client";
import { apiUrl, PAGE_SIZE, useFiles, type FileFilters } from "@/api/hooks";
import { useFeatureMap, prettyFeature } from "@/api/features";
import type { FileFacets, FileRow } from "@/api/types";
import { BandBadge, EmptyState, ErrorState, TrendMark } from "@/components/domain";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input, Select } from "@/components/ui/input";
import { Checkbox } from "@/components/ui/misc";
import { Dialog } from "@/components/ui/sheet";
import { SkeletonRows } from "@/components/ui/skeleton";
import { approx, int, topPct } from "@/lib/format";
import { BAND_INFO, BANDS, type Band } from "@/lib/risk";
import { deleteView, readJSON, savedViews, saveView, writeJSON, type SavedView } from "@/lib/storage";
import { cn } from "@/lib/utils";
import { useAnalysisCtx, useOpenFile } from "./context";

const FILTER_KEYS = ["q", "band", "language", "folder", "driver", "trend"] as const;

/** Columns sorted descending on first click (bigger = more interesting). */
const DESC_FIRST = new Set(["predicted", "percentile", "actual_last_year", "loc"]);
const COLS_KEY = "cr.cols";
const ROW_H = 41;

const col = createColumnHelper<FileRow>();

export default function FilesTab() {
  const { analysis } = useAnalysisCtx();
  const [sp, setSp] = useSearchParams();
  const openFile = useOpenFile();
  const fmap = useFeatureMap();

  const filters: FileFilters = useMemo(
    () => ({
      q: sp.get("q") || undefined,
      band: sp.get("band") || undefined,
      language: sp.get("language") || undefined,
      folder: sp.get("folder") || undefined,
      driver: sp.get("driver") || undefined,
      trend: sp.get("trend") || undefined,
      sort: sp.get("sort") || "rank",
      order: sp.get("order") === "desc" ? "desc" : "asc",
    }),
    [sp],
  );

  const setParams = (patch: Record<string, string | undefined>) =>
    setSp(
      (prev) => {
        const n = new URLSearchParams(prev);
        for (const [k, v] of Object.entries(patch)) {
          if (v) n.set(k, v);
          else n.delete(k);
        }
        return n;
      },
      { replace: true },
    );

  // search box: local state, pushed to the URL after a pause
  const [qInput, setQInput] = useState(filters.q ?? "");
  useEffect(() => setQInput(filters.q ?? ""), [filters.q]);
  useEffect(() => {
    if ((filters.q ?? "") === qInput) return;
    const t = setTimeout(() => setParams({ q: qInput || undefined }), 300);
    return () => clearTimeout(t);
  }, [qInput]); // only when the text changes

  const q = useFiles(analysis.id, filters);
  const rows = useMemo(() => q.data?.pages.flatMap((p) => p.items) ?? [], [q.data]);
  const first = q.data?.pages[0];
  const facets = first?.facets ?? null;
  const total = first?.total ?? 0;
  const totalAll = first?.total_all ?? 0;

  const [visibility, setVisibility] = useState<VisibilityState>(() => readJSON(COLS_KEY, { folder: false, loc: false }));
  useEffect(() => writeJSON(COLS_KEY, visibility), [visibility]);
  const [selection, setSelection] = useState<RowSelectionState>({});

  const sortBy = (key: string) => {
    if (filters.sort === key) setParams({ sort: key, order: filters.order === "asc" ? "desc" : "asc" });
    else setParams({ sort: key, order: DESC_FIRST.has(key) ? "desc" : "asc" });
  };

  const columns = useMemo(
    () => [
      col.display({
        id: "select",
        enableHiding: false,
        meta: { width: 40 },
        header: ({ table }) => (
          <Checkbox
            aria-label="Select all loaded files"
            checked={table.getIsAllRowsSelected() ? true : table.getIsSomeRowsSelected() ? "indeterminate" : false}
            onCheckedChange={(v) => table.toggleAllRowsSelected(!!v)}
          />
        ),
        cell: ({ row }) => (
          <Checkbox
            aria-label={`Select ${row.original.path}`}
            checked={row.getIsSelected()}
            onCheckedChange={(v) => row.toggleSelected(!!v)}
            onClick={(e) => e.stopPropagation()}
          />
        ),
      }),
      col.accessor("rank", {
        header: "#",
        enableHiding: false,
        meta: { width: 64, sort: "rank" },
        cell: (c) => <span className="text-muted-foreground">{int(c.getValue())}</span>,
      }),
      col.accessor("path", {
        header: "File",
        enableHiding: false,
        meta: { width: undefined, sort: "path" },
        cell: (c) => {
          const p = c.getValue();
          const i = p.lastIndexOf("/");
          return (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                openFile(p);
              }}
              className="block w-full truncate rounded text-left font-mono text-xs hover:underline focus-visible:outline-2 focus-visible:outline-ring cursor-pointer"
              title={p}
            >
              {i >= 0 && <span className="text-muted-foreground">{p.slice(0, i + 1)}</span>}
              <span className="font-medium">{p.slice(i + 1)}</span>
            </button>
          );
        },
      }),
      col.accessor("predicted", {
        header: "Predicted",
        meta: { width: 96, sort: "predicted", align: "right" },
        cell: (c) => <span className="font-medium">{approx(c.getValue())}</span>,
      }),
      col.accessor("band", {
        header: "Risk",
        meta: { width: 150, sort: "percentile" },
        cell: (c) => (
          <span className="inline-flex items-center gap-2">
            <BandBadge band={c.getValue()} />
            <span className="text-[11px] text-muted-foreground">{topPct(c.row.original.top_pct)}</span>
          </span>
        ),
      }),
      col.accessor("actual_last_year", {
        header: "Last 12 mo",
        meta: { width: 96, sort: "actual_last_year", align: "right" },
        cell: (c) => int(c.getValue()),
      }),
      col.accessor("trend", {
        header: "Trend",
        meta: { width: 90, sort: "trend" },
        cell: (c) => <TrendMark trend={c.getValue()} />,
      }),
      col.accessor("driver_label", {
        id: "driver",
        header: "Top driver",
        meta: { width: 190, sort: "driver" },
        cell: (c) =>
          c.getValue() ? (
            <span className="block truncate text-xs" title={c.getValue() ?? ""}>
              {c.getValue()} <span aria-hidden>{(c.row.original.driver_effect ?? 0) >= 0 ? "↑" : "↓"}</span>
              <span className="sr-only">{(c.row.original.driver_effect ?? 0) >= 0 ? "raises" : "lowers"} the prediction</span>
            </span>
          ) : (
            <span className="text-muted-foreground">–</span>
          ),
      }),
      col.accessor("language", {
        header: "Language",
        meta: { width: 100, sort: "language" },
        cell: (c) => <span className="text-xs">{c.getValue()}</span>,
      }),
      col.accessor("loc", {
        header: "LOC",
        meta: { width: 80, sort: "loc", align: "right" },
        cell: (c) => int(c.getValue()),
      }),
      col.accessor("folder", {
        header: "Folder",
        meta: { width: 180, sort: "folder" },
        cell: (c) => <span className="block truncate font-mono text-xs text-muted-foreground" title={c.getValue()}>{c.getValue() || "(root)"}</span>,
      }),
    ],
    [openFile],
  );

  const table = useReactTable({
    data: rows,
    columns,
    getRowId: (r) => r.path,
    state: { columnVisibility: visibility, rowSelection: selection },
    onColumnVisibilityChange: setVisibility,
    onRowSelectionChange: setSelection,
    manualSorting: true,
    enableRowSelection: true,
    getCoreRowModel: getCoreRowModel(),
  });

  // --- virtual rows -----------------------------------------------------------
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRows = table.getRowModel().rows;
  const virt = useVirtualizer({
    count: tableRows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_H,
    overscan: 14,
  });
  const items = virt.getVirtualItems();
  const lastIndex = items.length ? items[items.length - 1].index : 0;
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = q;
  useEffect(() => {
    if (lastIndex >= tableRows.length - 25 && hasNextPage && !isFetchingNextPage) fetchNextPage();
  }, [lastIndex, tableRows.length, hasNextPage, isFetchingNextPage, fetchNextPage]);
  // back to the top when the filter or sort changes (not when the drawer opens)
  const filterKey = JSON.stringify(filters);
  useEffect(() => {
    scrollRef.current?.scrollTo?.({ top: 0 });
  }, [filterKey]);

  const padTop = items.length ? items[0].start : 0;
  const padBottom = items.length ? virt.getTotalSize() - items[items.length - 1].end : 0;
  const visibleCols = table.getVisibleLeafColumns();

  const activeFilters = FILTER_KEYS.filter((k) => !!filters[k]);
  const selectedPaths = Object.keys(selection).filter((k) => selection[k]);

  const clearFilters = () => setParams(Object.fromEntries(FILTER_KEYS.map((k) => [k, undefined])));
  const filterQs = Object.fromEntries(FILTER_KEYS.map((k) => [k, filters[k]]));
  const currentView: Omit<SavedView, "name"> = {
    params: Object.fromEntries(
      [...FILTER_KEYS.map((k) => [k, filters[k] ?? ""]), ["sort", filters.sort], ["order", filters.order]].filter(([, v]) => v),
    ),
    columns: visibility,
  };
  const exportFiltered = apiUrl(`/analyses/${analysis.id}/export.csv${qs(filterQs)}`);
  const exportSelected = apiUrl(`/analyses/${analysis.id}/export.csv${qs({ paths: selectedPaths.join("\n") })}`);

  return (
    <div className="space-y-3">
      {/* toolbar */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative min-w-56 flex-1 sm:max-w-xs">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input
            type="search"
            value={qInput}
            onChange={(e) => setQInput(e.target.value)}
            placeholder="Filter by path…"
            aria-label="Filter files by path"
            className="pl-8"
          />
        </div>
        <FacetSelect label="Language" value={filters.language} facets={facets?.languages} onChange={(v) => setParams({ language: v })} />
        <FacetSelect label="Folder" value={filters.folder} facets={facets?.folders} onChange={(v) => setParams({ folder: v })} />
        <FacetSelect
          label="Driver"
          value={filters.driver}
          facets={facets?.drivers}
          display={(n) => fmap[n]?.label ?? prettyFeature(n)}
          onChange={(v) => setParams({ driver: v })}
        />
        <Select aria-label="Trend" value={filters.trend ?? ""} onChange={(e) => setParams({ trend: e.target.value || undefined })}>
          <option value="">Any trend</option>
          <option value="up">↑ Rising</option>
          <option value="flat">→ Steady</option>
          <option value="down">↓ Falling</option>
        </Select>
        <div className="ml-auto flex items-center gap-2">
          <ColumnsMenu table={table} />
          <ViewsMenu
            current={currentView}
            onApply={(v) => {
              setSp(
                (prev) => {
                  const n = new URLSearchParams();
                  const file = prev.get("file");
                  if (file) n.set("file", file);
                  for (const [k, val] of Object.entries(v.params)) if (val) n.set(k, val);
                  return n;
                },
                { replace: true },
              );
              setVisibility(v.columns);
            }}
          />
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="outline" size="sm"><Download /> Export</Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem asChild>
                <a href={exportFiltered} download>
                  {activeFilters.length ? `Filtered files (${int(total)})` : `All files (${int(totalAll)})`} · CSV
                </a>
              </DropdownMenuItem>
              <DropdownMenuItem asChild disabled={!selectedPaths.length}>
                <a href={selectedPaths.length ? exportSelected : undefined} download aria-disabled={!selectedPaths.length}>
                  Selected files ({selectedPaths.length}) · CSV
                </a>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>

      {/* band chips + summary */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Risk:</span>
        {BANDS.map((b) => {
          const on = (filters.band ?? "").split(",").includes(b);
          const count = facets?.bands.find((f) => f.name === b)?.count;
          return (
            <button
              key={b}
              type="button"
              aria-pressed={on}
              onClick={() => {
                const set = new Set((filters.band ?? "").split(",").filter(Boolean) as Band[]);
                if (on) set.delete(b);
                else set.add(b);
                setParams({ band: BANDS.filter((x) => set.has(x)).join(",") || undefined });
              }}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md border px-1.5 py-1 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-ring cursor-pointer",
                on ? "border-primary bg-primary-soft" : "bg-card hover:border-primary/40",
              )}
              title={BAND_INFO[b].range}
            >
              <BandBadge band={b} />
              {count != null && <span className="tabular text-muted-foreground">{int(count)}</span>}
            </button>
          );
        })}
        {activeFilters.length > 0 && (
          <Button variant="ghost" size="sm" onClick={clearFilters}>
            <FilterX /> Clear filters
          </Button>
        )}
        <span className="ml-auto text-xs text-muted-foreground tabular" aria-live="polite">
          {q.isLoading ? "Loading…" : `${int(total)} of ${int(totalAll)} files`}
          {selectedPaths.length ? ` · ${selectedPaths.length} selected` : ""}
        </span>
      </div>

      {/* table */}
      {q.error ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : q.isLoading ? (
        <SkeletonRows rows={12} />
      ) : rows.length === 0 ? (
        <EmptyState
          title="No files match these filters"
          icon={<Search />}
          action={
            <Button variant="outline" size="sm" onClick={clearFilters}>
              <FilterX /> Clear filters
            </Button>
          }
        >
          Try a shorter path fragment or remove a filter.
        </EmptyState>
      ) : (
        <div
          ref={scrollRef}
          className={cn("h-[calc(100vh-17rem)] min-h-96 overflow-auto rounded-xl border bg-card scrollbar-thin", q.isPlaceholderData && "opacity-70")}
          aria-busy={q.isFetching}
        >
          <table className="w-full min-w-[56rem] table-fixed text-sm tabular" aria-rowcount={total + 1}>
            <colgroup>
              {visibleCols.map((c) => (
                <col key={c.id} style={{ width: (c.columnDef.meta as ColMeta | undefined)?.width }} />
              ))}
            </colgroup>
            <thead className="sticky top-0 z-10 bg-card shadow-[0_1px_0_var(--border)]">
              {table.getHeaderGroups().map((hg) => (
                <tr key={hg.id}>
                  {hg.headers.map((h) => {
                    const meta = h.column.columnDef.meta as ColMeta | undefined;
                    const active = meta?.sort && filters.sort === meta.sort;
                    return (
                      <th
                        key={h.id}
                        scope="col"
                        aria-sort={active ? (filters.order === "asc" ? "ascending" : "descending") : undefined}
                        className={cn("h-10 px-3 text-xs font-medium text-muted-foreground", meta?.align === "right" ? "text-right" : "text-left")}
                      >
                        {meta?.sort ? (
                          <button
                            type="button"
                            onClick={() => sortBy(meta.sort!)}
                            className={cn(
                              "inline-flex items-center gap-1 rounded hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring cursor-pointer",
                              active && "text-foreground",
                            )}
                          >
                            {flexRender(h.column.columnDef.header, h.getContext())}
                            {active ? (
                              filters.order === "asc" ? <ArrowUp className="size-3" aria-hidden /> : <ArrowDown className="size-3" aria-hidden />
                            ) : (
                              <ArrowUpDown className="size-3 opacity-40" aria-hidden />
                            )}
                          </button>
                        ) : (
                          flexRender(h.column.columnDef.header, h.getContext())
                        )}
                      </th>
                    );
                  })}
                </tr>
              ))}
            </thead>
            <tbody>
              {padTop > 0 && (
                <tr aria-hidden>
                  <td style={{ height: padTop }} colSpan={visibleCols.length} />
                </tr>
              )}
              {items.map((vi) => {
                const row = tableRows[vi.index];
                return (
                  <tr
                    key={row.id}
                    aria-rowindex={vi.index + 2}
                    data-state={row.getIsSelected() ? "selected" : undefined}
                    onClick={() => openFile(row.original.path)}
                    className="border-t hover:bg-accent/60 data-[state=selected]:bg-primary-soft/60 cursor-pointer"
                    style={{ height: ROW_H }}
                  >
                    {row.getVisibleCells().map((cell) => {
                      const meta = cell.column.columnDef.meta as ColMeta | undefined;
                      return (
                        <td key={cell.id} className={cn("overflow-hidden px-3", meta?.align === "right" && "text-right")}>
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
              {padBottom > 0 && (
                <tr aria-hidden>
                  <td style={{ height: padBottom }} colSpan={visibleCols.length} />
                </tr>
              )}
            </tbody>
          </table>
          {q.isFetchingNextPage && (
            <div className="border-t px-3 py-2 text-center text-xs text-muted-foreground">Loading more files…</div>
          )}
        </div>
      )}
      <p className="text-xs text-muted-foreground">
        Rows load {PAGE_SIZE} at a time as you scroll. Click a row to see why the model ranks it there. Predicted values are
        estimates (≈); "Last 12 mo" is the real commit count.
      </p>
    </div>
  );
}

interface ColMeta {
  width?: number;
  sort?: string;
  align?: "right";
}

function FacetSelect({
  label,
  value,
  facets,
  onChange,
  display = (n) => n,
}: {
  label: string;
  value: string | undefined;
  facets: FileFacets["languages"] | undefined;
  onChange: (v: string | undefined) => void;
  display?: (name: string) => string;
}) {
  const opts = facets?.filter((f) => f.name) ?? [];
  // keep the current value selectable even before facets arrive
  const has = !value || opts.some((o) => o.name === value);
  return (
    <Select aria-label={label} value={value ?? ""} onChange={(e) => onChange(e.target.value || undefined)} className="max-w-48">
      <option value="">Any {label.toLowerCase()}</option>
      {!has && value && <option value={value}>{display(value)}</option>}
      {opts.map((f) => (
        <option key={f.name} value={f.name}>
          {display(f.name)} ({f.count})
        </option>
      ))}
    </Select>
  );
}

function ColumnsMenu({ table }: { table: Table<FileRow> }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="sm"><Columns3 /> Columns</Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuLabel>Show columns</DropdownMenuLabel>
        {table
          .getAllLeafColumns()
          .filter((c) => c.getCanHide())
          .map((c) => (
            <DropdownMenuCheckboxItem
              key={c.id}
              checked={c.getIsVisible()}
              onCheckedChange={(v) => c.toggleVisibility(!!v)}
              onSelect={(e) => e.preventDefault()}
            >
              {typeof c.columnDef.header === "string" ? c.columnDef.header : c.id}
            </DropdownMenuCheckboxItem>
          ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ViewsMenu({ current, onApply }: { current: Omit<SavedView, "name">; onApply: (v: SavedView) => void }) {
  const [views, setViews] = useState<SavedView[]>(() => savedViews());
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="outline" size="sm"><Bookmark /> Views</Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-64">
          <DropdownMenuItem onSelect={() => setOpen(true)}>
            <Bookmark /> Save current view…
          </DropdownMenuItem>
          {views.length > 0 && <DropdownMenuSeparator />}
          {views.length > 0 && <DropdownMenuLabel>Saved in this browser</DropdownMenuLabel>}
          {views.map((v) => (
            <div key={v.name} className="flex items-center">
              <DropdownMenuItem className="min-w-0 flex-1" onSelect={() => onApply(v)}>
                <span className="truncate">{v.name}</span>
              </DropdownMenuItem>
              <button
                type="button"
                aria-label={`Delete view ${v.name}`}
                onClick={() => setViews(deleteView(v.name))}
                className="rounded p-1.5 text-muted-foreground hover:bg-accent hover:text-destructive focus-visible:outline-2 focus-visible:outline-ring cursor-pointer"
              >
                <Trash2 className="size-3.5" />
              </button>
            </div>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={open} onOpenChange={setOpen} title="Save this view" description="Filters, sort order and visible columns are stored in this browser.">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            const n = name.trim();
            if (!n) return;
            setViews(saveView({ name: n, ...current }));
            setName("");
            setOpen(false);
          }}
          className="space-y-3"
        >
          <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Critical Python files" aria-label="View name" maxLength={60} />
          <div className="flex justify-end gap-2">
            <button type="button" className={buttonVariants({ variant: "ghost", size: "sm" })} onClick={() => setOpen(false)}>Cancel</button>
            <Button type="submit" size="sm" disabled={!name.trim()}>Save view</Button>
          </div>
        </form>
      </Dialog>
    </>
  );
}
