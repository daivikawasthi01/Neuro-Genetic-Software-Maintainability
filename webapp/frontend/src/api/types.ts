/** Aliases over the types generated from the backend's OpenAPI schema (npm run gen:api). */
import type { components } from "./schema";

type S = components["schemas"];

export type AnalysisOut = S["AnalysisOut"];
export type AnalysisListItem = S["AnalysisListItem"];
export type AnalysisCreate = S["AnalysisCreate"];
export type PreflightRequest = S["PreflightRequest"];
export type PreflightResponse = S["PreflightResponse"];
export type ExampleRepo = S["ExampleRepo"];
export type StageInfo = S["StageInfo"];
export type Summary = S["Summary"];
export type Trust = S["Trust"];
export type Insight = S["Insight"];
export type FileRow = S["FileRow"];
export type FilePage = S["FilePage"];
export type FileFacets = S["FileFacets"];
export type Facet = S["Facet"];
export type FileDetail = S["FileDetail"];
export type ShapItem = S["ShapItem"];
export type MetricRow = S["MetricRow"];
export type SimilarFile = S["SimilarFile"];
export type Overview = S["Overview"];
export type Breakdown = S["Breakdown"];
export type HistBin = S["HistBin"];
export type TreeNode = S["TreeNode"];
export type ModelCard = S["ModelCard"];
export type ModelFeature = S["ModelFeature"];
export type ArmMetrics = S["ArmMetrics"];
export type GASummary = S["GASummary"];
export type Importance = S["Importance"];
export type Backtest = S["Backtest"];
export type Scores = S["Scores"];
export type Miss = S["Miss"];
export type LiftPoint = S["LiftPoint"];
export type ScatterPoint = S["ScatterPoint"];
export type CompareOut = S["CompareOut"];
export type CompareSide = S["CompareSide"];
export type RankMove = S["RankMove"];
export type FileComparison = S["FileComparison"];
export type Research = S["Research"];
export type ResearchRepo = S["ResearchRepo"];
export type ResearchArm = S["ResearchArm"];
export type FeatureInfo = S["FeatureInfo"];
export type Health = S["Health"];

export type AnalysisStatus = AnalysisOut["status"];

export const TERMINAL: AnalysisStatus[] = ["done", "failed", "cancelled"];

/** Server-sent event payloads from GET /api/v1/analyses/{id}/events. */
export interface StageEvent {
  stage: string;
  status: StageInfo["status"];
  detail?: string | null;
  label?: string;
  seconds?: number;
  partial?: number | null;
  ts?: string;
}

export interface GAEvent {
  generation: number;
  generations: number;
  best_fitness: number;
  best_mse: number;
  cv_r2: number | null;
  n_features: number;
  best_features: string[];
  diversity: number;
  evaluations: number;
  phase: "main" | "backtest";
  ts?: string;
}

export interface LogEvent {
  id?: number;
  level: "info" | "warning" | "error";
  msg: string;
  ts?: string;
}

export interface ErrorEvent {
  stage: string | null;
  message: string;
  ts?: string;
}
