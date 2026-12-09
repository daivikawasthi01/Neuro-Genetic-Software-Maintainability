/** Risk bands and the sequential, colour-blind-safe risk scale (ColorBrewer YlOrBr). */

export type Band = "critical" | "high" | "moderate" | "low";

export const BANDS: Band[] = ["critical", "high", "moderate", "low"];

export const RISK_STOPS = ["#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#8c2d04"];

/** Diverging scale for "difference vs last year" (ColorBrewer PuOr, colour-blind safe). */
export const DIVERGING_STOPS = [
  "#542788",
  "#8073ac",
  "#b2abd2",
  "#d8daeb",
  "#f7f7f7",
  "#fee0b6",
  "#fdb863",
  "#e08214",
  "#b35806",
];

export const BAND_INFO: Record<Band, { label: string; range: string; bg: string; fg: string; edge: number }> = {
  critical: { label: "Critical", range: "top 5% of files", bg: "#8c2d04", fg: "#ffffff", edge: 5 },
  high: { label: "High", range: "top 5–20% of files", bg: "#ec7014", fg: "#1f1300", edge: 20 },
  moderate: { label: "Moderate", range: "top 20–50% of files", bg: "#fec44f", fg: "#2a1a00", edge: 50 },
  low: { label: "Low", range: "bottom 50% of files", bg: "#fff7bc", fg: "#3b3000", edge: 100 },
};

/** Band from top_pct (rank / n * 100), mirroring services/present.py. */
export function bandFor(topPct: number): Band {
  if (topPct <= 5 + 1e-9) return "critical";
  if (topPct <= 20 + 1e-9) return "high";
  if (topPct <= 50 + 1e-9) return "moderate";
  return "low";
}

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

function rgbToHex([r, g, b]: [number, number, number]): string {
  return "#" + [r, g, b].map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
}

/** Interpolate a colour from `stops` at t in [0, 1]. */
export function scaleColor(t: number, stops: string[] = RISK_STOPS): string {
  if (!Number.isFinite(t)) t = 0;
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = hexToRgb(stops[i]);
  const b = hexToRgb(stops[i + 1]);
  return rgbToHex([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]);
}

/** Colour for a risk percentile (0-100, 100 = riskiest). */
export function riskColor(percentile: number): string {
  return scaleColor(percentile / 100);
}

/** Readable text colour (near-black or white) on a background colour. */
export function textOn(bg: string): string {
  const [r, g, b] = hexToRgb(bg).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return L > 0.22 ? "#111827" : "#ffffff";
}

export const TREND_INFO = {
  up: { label: "Rising", symbol: "↑", hint: "predicted to change more than last year" },
  down: { label: "Falling", symbol: "↓", hint: "predicted to change less than last year" },
  flat: { label: "Steady", symbol: "→", hint: "about as much change as last year" },
} as const;
