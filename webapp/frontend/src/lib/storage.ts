/** Small localStorage helpers (never throw: private mode, quota). */

export function readJSON<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function writeJSON(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* ignore */
  }
}

const RECENT = "cr.recent";

/** Analyses started or opened in this browser, newest first. */
export function recentIds(): string[] {
  return readJSON<string[]>(RECENT, []);
}

export function rememberAnalysis(id: string): void {
  const ids = [id, ...recentIds().filter((x) => x !== id)].slice(0, 30);
  writeJSON(RECENT, ids);
}

export interface SavedView {
  name: string;
  params: Record<string, string>;
  columns: Record<string, boolean>;
}

const VIEWS = "cr.views";

export function savedViews(): SavedView[] {
  return readJSON<SavedView[]>(VIEWS, []);
}

export function saveView(v: SavedView): SavedView[] {
  const all = [v, ...savedViews().filter((x) => x.name !== v.name)].slice(0, 20);
  writeJSON(VIEWS, all);
  return all;
}

export function deleteView(name: string): SavedView[] {
  const all = savedViews().filter((x) => x.name !== name);
  writeJSON(VIEWS, all);
  return all;
}
