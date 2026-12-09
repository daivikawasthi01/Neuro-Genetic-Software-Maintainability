import { useCallback } from "react";
import { useOutletContext, useSearchParams } from "react-router";
import type { AnalysisOut } from "@/api/types";

export interface AnalysisCtx {
  analysis: AnalysisOut;
}

export function useAnalysisCtx(): AnalysisCtx {
  return useOutletContext<AnalysisCtx>();
}

/** Open the file drawer: it is driven by the ?file= search parameter (deep-linkable). */
export function useOpenFile() {
  const [, setSp] = useSearchParams();
  return useCallback(
    (path: string) =>
      setSp(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("file", path);
          return next;
        },
        { replace: false },
      ),
    [setSp],
  );
}
