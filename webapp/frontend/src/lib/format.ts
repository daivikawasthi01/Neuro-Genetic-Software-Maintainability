/** Number and date formatting. Counts are predictions, so they are always shown as "≈". */

const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

export function int(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "–";
  return nf0.format(Math.round(v));
}

/** "≈ 14", "≈ 2.4", "≈ 0": one decimal below 10, whole numbers above. */
export function approx(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "–";
  if (v < 0.05) return "≈ 0";
  return "≈ " + (v < 10 ? nf1.format(v) : nf0.format(v));
}

export function pct(v: number | null | undefined, digits = 0): string {
  if (v == null || Number.isNaN(v)) return "–";
  return (v * 100).toFixed(digits) + "%";
}

export function num(v: number | null | undefined, digits = 2): string {
  if (v == null || Number.isNaN(v)) return "–";
  return v.toFixed(digits);
}

export function signed(v: number | null | undefined, digits = 2): string {
  if (v == null || Number.isNaN(v)) return "–";
  const s = Math.abs(v).toFixed(digits);
  return (v >= 0 ? "+" : "−") + s;
}

/** Compact feature values: integers stay integers, ratios get 2-3 digits. */
export function featureValue(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (Number.isInteger(v)) return nf0.format(v);
  if (a >= 100) return nf0.format(v);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

/** "top 3%" from top_pct (rank / n * 100). */
export function topPct(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "–";
  if (v < 1) return "top " + v.toFixed(1) + "%";
  return "top " + Math.round(v) + "%";
}

export function date(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  return d.toISOString().slice(0, 10);
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function relative(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "–";
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return "–";
  const s = Math.round((now - t) / 1000);
  if (s < 45) return "just now";
  const m = Math.round(s / 60);
  if (m < 60) return m + " min ago";
  const h = Math.round(m / 60);
  if (h < 36) return h + " h ago";
  const d = Math.round(h / 24);
  if (d < 45) return d + " days ago";
  return date(iso);
}

export function duration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return "";
  if (seconds < 1) return "<1 s";
  if (seconds < 60) return Math.round(seconds) + " s";
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  if (m < 60) return s ? `${m} min ${s} s` : `${m} min`;
  const h = Math.floor(m / 60);
  return `${h} h ${m % 60} min`;
}

export function sha7(sha: string | null | undefined): string {
  return sha ? sha.slice(0, 7) : "–";
}

/** Split "text with `code` spans" into parts for rendering. */
export function splitCode(text: string): { code: boolean; text: string }[] {
  const out: { code: boolean; text: string }[] = [];
  const re = /`([^`]+)`/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push({ code: false, text: text.slice(last, m.index) });
    out.push({ code: true, text: m[1] });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ code: false, text: text.slice(last) });
  return out;
}
