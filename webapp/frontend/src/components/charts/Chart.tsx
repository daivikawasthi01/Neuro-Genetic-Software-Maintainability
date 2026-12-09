import { useEffect, useMemo, useRef } from "react";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";
import { echarts, type EChartsOption } from "./echarts";

export interface ChartColors {
  text: string;
  muted: string;
  grid: string;
  axis: string;
  bg: string;
  primary: string;
  persistence: string;
  random: string;
  perfect: string;
  positive: string;
  negative: string;
  tooltipBg: string;
  tooltipBorder: string;
  dark: boolean;
}

/** One chart style for the whole app: thin lines, muted grid, readable in both themes. */
export function useChartColors(): ChartColors {
  const { resolved } = useTheme();
  return useMemo(() => {
    const dark = resolved === "dark";
    return {
      dark,
      text: dark ? "#d1d5db" : "#374151",
      muted: dark ? "#9ca3af" : "#6b7280",
      grid: dark ? "#1f2937" : "#eef0f3",
      axis: dark ? "#374151" : "#d1d5db",
      bg: dark ? "#111827" : "#ffffff",
      primary: dark ? "#818cf8" : "#4f46e5",
      persistence: dark ? "#fbbf24" : "#d97706",
      random: dark ? "#6b7280" : "#9ca3af",
      perfect: dark ? "#34d399" : "#059669",
      positive: dark ? "#fb923c" : "#cc4c02",
      negative: dark ? "#60a5fa" : "#2563eb",
      tooltipBg: dark ? "#111827" : "#ffffff",
      tooltipBorder: dark ? "#374151" : "#e5e7eb",
    };
  }, [resolved]);
}

export function baseTooltip(c: ChartColors) {
  return {
    backgroundColor: c.tooltipBg,
    borderColor: c.tooltipBorder,
    borderWidth: 1,
    textStyle: { color: c.text, fontSize: 12, fontFamily: "Inter, sans-serif" },
    extraCssText: "box-shadow: 0 6px 18px rgba(0,0,0,.12); border-radius: 8px;",
    confine: true,
  };
}

export function axisStyle(c: ChartColors) {
  return {
    axisLine: { lineStyle: { color: c.axis } },
    axisTick: { show: false },
    axisLabel: { color: c.muted, fontSize: 11, fontFamily: "Inter, sans-serif" },
    splitLine: { lineStyle: { color: c.grid } },
    nameTextStyle: { color: c.muted, fontSize: 11 },
  };
}

/**
 * An ECharts canvas. `label` is the text alternative for screen readers; give a
 * fuller description via `description` (rendered visually hidden).
 */
export function Chart({
  option,
  height = 260,
  label,
  description,
  className,
  onClick,
  notMerge = true,
}: {
  option: EChartsOption;
  height?: number | string;
  label: string;
  description?: string;
  className?: string;
  onClick?: (params: unknown) => void;
  notMerge?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);
  const clickRef = useRef(onClick);
  clickRef.current = onClick;

  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, undefined, { renderer: "canvas" });
    inst.current = chart;
    chart.on("click", (p) => clickRef.current?.(p));
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      chart.dispose();
      inst.current = null;
    };
  }, []);

  useEffect(() => {
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    inst.current?.setOption(
      { animation: !reduce, aria: { enabled: true, label: { description: description ?? label } }, ...option },
      { notMerge },
    );
  }, [option, label, description, notMerge]);

  return (
    <figure className={cn("relative w-full", className)}>
      <div ref={ref} role="img" aria-label={label} style={{ height, width: "100%" }} />
      {description && <figcaption className="sr-only">{description}</figcaption>}
    </figure>
  );
}
