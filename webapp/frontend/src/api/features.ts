import { useMemo } from "react";
import { useFeatures } from "./hooks";
import type { FeatureInfo } from "./types";

/** name -> feature info (label, category), from GET /api/v1/features. */
export function useFeatureMap(): Record<string, FeatureInfo> {
  const { data } = useFeatures();
  return useMemo(() => Object.fromEntries((data ?? []).map((f) => [f.name, f])), [data]);
}

export function prettyFeature(name: string): string {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}
