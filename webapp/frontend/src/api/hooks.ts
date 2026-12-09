/** TanStack Query hooks over the REST API. */
import {
  keepPreviousData,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { api, qs } from "./client";
import type {
  AnalysisCreate,
  AnalysisListItem,
  AnalysisOut,
  Backtest,
  CompareOut,
  ExampleRepo,
  FeatureInfo,
  FileDetail,
  FilePage,
  ModelCard,
  Overview,
  PreflightRequest,
  PreflightResponse,
  Research,
  TreeNode,
} from "./types";
import { TERMINAL } from "./types";

export const keys = {
  analysis: (id: string) => ["analysis", id] as const,
  analyses: (p: object) => ["analyses", p] as const,
  examples: ["examples"] as const,
  overview: (id: string) => ["overview", id] as const,
  files: (id: string, f: object) => ["files", id, f] as const,
  file: (id: string, path: string) => ["file", id, path] as const,
  treemap: (id: string) => ["treemap", id] as const,
  model: (id: string) => ["model", id] as const,
  backtest: (id: string) => ["backtest", id] as const,
  compare: (a: string, b: string) => ["compare", a, b] as const,
  research: ["research"] as const,
  features: ["features"] as const,
};

export function useAnalysis(id: string | undefined) {
  return useQuery({
    queryKey: keys.analysis(id ?? ""),
    queryFn: () => api<AnalysisOut>(`/analyses/${id}`),
    enabled: !!id,
    // SSE invalidates on every stage change; polling is the fallback if the stream drops.
    refetchInterval: (q) => {
      const s = q.state.data?.status;
      return s && !TERMINAL.includes(s) ? 5000 : false;
    },
  });
}

export function useAnalyses(params: { limit?: number; status?: string; ids?: string[]; repo?: string } = {}) {
  const { ids, ...rest } = params;
  return useQuery({
    queryKey: keys.analyses(params),
    queryFn: () =>
      api<AnalysisListItem[]>(`/analyses${qs({ ...rest, ids: ids && ids.length ? ids.join(",") : undefined })}`),
    enabled: !ids || ids.length > 0,
    refetchInterval: (q) => (q.state.data?.some((a) => !TERMINAL.includes(a.status)) ? 8000 : false),
  });
}

export function useExamples() {
  return useQuery({ queryKey: keys.examples, queryFn: () => api<ExampleRepo[]>("/examples") });
}

export function useOverview(id: string) {
  return useQuery({ queryKey: keys.overview(id), queryFn: () => api<Overview>(`/analyses/${id}/overview`) });
}

export interface FileFilters {
  q?: string;
  band?: string;
  language?: string;
  folder?: string;
  driver?: string;
  trend?: string;
  sort: string;
  order: "asc" | "desc";
}

export const PAGE_SIZE = 500;

export function useFiles(id: string, filters: FileFilters) {
  return useInfiniteQuery({
    queryKey: keys.files(id, filters),
    queryFn: ({ pageParam }) =>
      api<FilePage>(
        `/analyses/${id}/files${qs({
          ...filters,
          offset: pageParam,
          limit: PAGE_SIZE,
          facets: pageParam === 0 ? true : undefined,
        })}`,
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => (last.offset + last.items.length < last.total ? last.offset + last.items.length : undefined),
    placeholderData: keepPreviousData,
  });
}

export function useFileDetail(id: string, path: string | null) {
  return useQuery({
    queryKey: keys.file(id, path ?? ""),
    queryFn: () => api<FileDetail>(`/analyses/${id}/file${qs({ path })}`),
    enabled: !!path,
  });
}

export function useTreemap(id: string) {
  return useQuery({
    queryKey: keys.treemap(id),
    queryFn: () => api<TreeNode>(`/analyses/${id}/treemap`),
    staleTime: Infinity,
  });
}

export function useModelCard(id: string, enabled = true) {
  return useQuery({
    queryKey: keys.model(id),
    queryFn: () => api<ModelCard>(`/analyses/${id}/model`),
    enabled,
    staleTime: Infinity,
  });
}

export function useBacktest(id: string) {
  return useQuery({
    queryKey: keys.backtest(id),
    queryFn: () => api<Backtest>(`/analyses/${id}/backtest`),
    staleTime: Infinity,
  });
}

export function useCompare(a: string | null, b: string | null) {
  return useQuery({
    queryKey: keys.compare(a ?? "", b ?? ""),
    queryFn: () => api<CompareOut>(`/compare${qs({ a, b })}`),
    enabled: !!a && !!b && a !== b,
  });
}

export function useResearch() {
  return useQuery({ queryKey: keys.research, queryFn: () => api<Research>("/research"), staleTime: Infinity });
}

export function useFeatures() {
  return useQuery({ queryKey: keys.features, queryFn: () => api<FeatureInfo[]>("/features"), staleTime: Infinity });
}

export function usePreflight() {
  return useMutation({
    mutationFn: (body: PreflightRequest) => api<PreflightResponse>("/preflight", { method: "POST", json: body }),
  });
}

export function useCreateAnalysis() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: AnalysisCreate) => api<AnalysisOut>("/analyses", { method: "POST", json: body }),
    onSuccess: (a) => {
      qc.setQueryData(keys.analysis(a.id), a);
      qc.invalidateQueries({ queryKey: ["analyses"] });
    },
  });
}

export function useCancel(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api<AnalysisOut>(`/analyses/${id}/cancel`, { method: "POST" }),
    onSuccess: (a) => qc.setQueryData(keys.analysis(id), a),
  });
}

export function useRetry(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api<AnalysisOut>(`/analyses/${id}/retry`, { method: "POST" }),
    onSuccess: (a) => {
      qc.setQueryData(keys.analysis(a.id), a);
      qc.invalidateQueries({ queryKey: ["analyses"] });
    },
  });
}

/** Absolute URL for a download or link (exports, badge). */
export function apiUrl(path: string): string {
  return `/api/v1${path}`;
}
