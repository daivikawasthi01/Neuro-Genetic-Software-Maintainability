"""API request and response models. The frontend's TypeScript types are generated
from the OpenAPI schema these produce (frontend: `npm run gen:api`)."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Band = Literal["critical", "high", "moderate", "low"]
Status = Literal["queued", "running", "done", "failed", "cancelled"]


# --- meta ---------------------------------------------------------------------------
class Health(BaseModel):
    status: str
    version: str
    pipeline_version: str
    queued: int
    running: int
    embedded_worker: bool


class FeatureInfo(BaseModel):
    name: str
    label: str
    category: Literal["A", "B", "C"]
    category_name: str
    description: str


# --- preflight / create ---------------------------------------------------------------
class PreflightRequest(BaseModel):
    url: str
    branch: Optional[str] = None
    window_months: Literal[6, 12, 24] = 12


class PreflightResponse(BaseModel):
    ok: bool
    owner: str
    name: str
    url: str
    description: Optional[str] = None
    stars: Optional[int] = None
    default_branch: Optional[str] = None
    branch: str
    head_sha: str
    head_date: Optional[str] = None
    size_mb: float
    language: Optional[str] = None
    languages: dict[str, float]
    supported_share: float
    estimated_files: int
    created_at: Optional[str] = None
    age_months: Optional[float] = None
    window_months: int = 12
    backtest_possible: bool
    errors: list[str]
    warnings: list[str]
    estimate_seconds: dict[str, int]
    cached_analysis_id: Optional[str] = None


class AnalysisCreate(BaseModel):
    url: str
    branch: Optional[str] = None
    window_months: Literal[6, 12, 24] = 12
    mode: Literal["quick", "full"] = "quick"
    ga_population: int = Field(10, ge=4, le=40)
    ga_generations: int = Field(8, ge=2, le=30)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    as_of: Optional[date] = None
    force: bool = False

    @field_validator("url")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


# --- analysis ----------------------------------------------------------------------------
class StageInfo(BaseModel):
    key: str
    label: str
    status: Literal["pending", "running", "done", "skipped", "failed"]
    detail: Optional[str] = None
    seconds: Optional[float] = None
    started: Optional[str] = None


class Trust(BaseModel):
    grade: Literal["A", "B", "C", "D"]
    label: str
    source: Literal["backtest", "cv"]
    spearman: Optional[float] = None
    capture20: Optional[float] = None
    r2: Optional[float] = None
    persistence_capture20: Optional[float] = None
    persistence_spearman: Optional[float] = None
    lift_vs_persistence: Optional[float] = None
    explanation: str


class Insight(BaseModel):
    kind: str
    text: str


class SummaryDates(BaseModel):
    today: str
    train_snapshot: str
    backtest_snapshot: Optional[str] = None


class Summary(BaseModel):
    n_files: int
    n_listed: int
    n_train_rows: int
    n_backtest_rows: Optional[int] = None
    top20_share: Optional[float] = None
    predicted_total: float
    riskiest_folder: Optional[str] = None
    riskiest_folder_share: Optional[float] = None
    trust: Trust
    selected_features: list[str]
    n_selected: int
    n_available: int
    languages: dict[str, int]
    dates: SummaryDates
    backtest_available: bool
    insights: list[Insight]


class AnalysisOut(BaseModel):
    id: str
    url: str
    owner: str
    name: str
    branch: Optional[str] = None
    commit_sha: Optional[str] = None
    as_of: Optional[str] = None
    window_months: int
    mode: Literal["quick", "full"]
    settings: dict[str, Any]
    status: Status
    stage: Optional[str] = None
    progress: float
    stages: list[StageInfo]
    error: Optional[str] = None
    error_stage: Optional[str] = None
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    pipeline_version: str
    is_example: bool
    has_results: bool
    queue_position: Optional[int] = None
    summary: Optional[Summary] = None
    cached: bool = False


class AnalysisListItem(BaseModel):
    id: str
    url: str
    owner: str
    name: str
    mode: Literal["quick", "full"]
    window_months: int
    status: Status
    progress: float
    created_at: str
    finished_at: Optional[str] = None
    commit_sha: Optional[str] = None
    as_of: Optional[str] = None
    is_example: bool
    trust_grade: Optional[str] = None
    n_files: Optional[int] = None
    language: Optional[str] = None


class ExampleRepo(BaseModel):
    owner: str
    name: str
    url: str
    language: str
    blurb: str
    analysis_id: Optional[str] = None
    trust_grade: Optional[str] = None
    n_files: Optional[int] = None


# --- files ---------------------------------------------------------------------------------
class FileRow(BaseModel):
    path: str
    folder: str
    language: str
    loc: float
    predicted: float
    rank: int
    percentile: float
    top_pct: float
    band: Band
    actual_last_year: float
    trend: Literal["up", "down", "flat"]
    driver: Optional[str] = None
    driver_label: Optional[str] = None
    driver_effect: Optional[float] = None


class Facet(BaseModel):
    name: str
    count: int


class FileFacets(BaseModel):
    bands: list[Facet]
    languages: list[Facet]
    folders: list[Facet]
    drivers: list[Facet]


class FilePage(BaseModel):
    total: int
    total_all: int
    offset: int
    limit: int
    items: list[FileRow]
    facets: Optional[FileFacets] = None


class ShapItem(BaseModel):
    feature: str
    label: str
    category: Literal["A", "B", "C"]
    value: float
    baseline_value: float
    phi: float


class ShapOut(BaseModel):
    base: float
    prediction: float
    method: Literal["exact", "sampled"]
    items: list[ShapItem]


class MetricRow(BaseModel):
    feature: str
    label: str
    category: Literal["A", "B", "C"]
    description: str
    value: float
    median: float
    p10: float
    p90: float
    min: float
    max: float
    percentile: float
    selected: bool


class SimilarFile(BaseModel):
    path: str
    distance: float
    predicted: float
    band: Band


class FileDetail(FileRow):
    github_url: str
    authors_12m: int
    shap: Optional[ShapOut] = None
    metrics: list[MetricRow]
    history: list[int]
    history_months: list[str]
    similar: list[SimilarFile]


# --- overview / treemap ---------------------------------------------------------------------
class Breakdown(BaseModel):
    name: str
    predicted: float
    share: float
    n_files: int


class HistBin(BaseModel):
    lo: float
    hi: float
    count: int


class Overview(BaseModel):
    summary: Summary
    top_files: list[FileRow]
    distribution: list[HistBin]
    by_folder: list[Breakdown]
    by_language: list[Breakdown]
    band_counts: dict[str, int]


class TreeNode(BaseModel):
    name: str
    path: str
    value: float
    predicted: float
    percentile: float
    actual: float
    actual_percentile: float
    delta: float
    band: Optional[Band] = None
    driver: Optional[str] = None
    n_files: int
    children: Optional[list["TreeNode"]] = None


TreeNode.model_rebuild()


# --- model card --------------------------------------------------------------------------------
class ModelFeature(FeatureInfo):
    selected: bool
    available: bool
    screened: bool
    screen_score: Optional[float] = None


class DroppedFeature(BaseModel):
    feature: str
    with_: list[str] = Field(alias="with")
    r: float

    model_config = {"populate_by_name": True}


class GAGeneration(BaseModel):
    generation: int
    best_mse: float
    best_fitness: float
    n_features: int
    mutation_rate: Optional[float] = None
    cv_r2: Optional[float] = None


class GASummary(BaseModel):
    history: list[GAGeneration]
    best_fitness: float
    best_mse: float
    search_mse: float
    reference_mse: float
    playoff_cv_r2: float
    search_argmax_changed: bool
    evaluations: int
    screened: list[str]
    settings: dict[str, Any]


class ArmMetrics(BaseModel):
    key: str
    label: str
    r2: Optional[float] = None
    r2_pooled: Optional[float] = None
    spearman: Optional[float] = None
    capture20: Optional[float] = None
    fold_r2: list[Optional[float]]


class CVResult(BaseModel):
    n_folds: int
    arms: list[ArmMetrics]
    protocol: str


class Importance(BaseModel):
    feature: str
    label: str
    category: Literal["A", "B", "C"]
    mean_abs_phi: float
    share: float


class ShapMeta(BaseModel):
    method: Literal["exact", "sampled"]
    permutations: int
    baseline: dict[str, float]
    baseline_prediction: float


class ModelCard(BaseModel):
    features: list[ModelFeature]
    selected_features: list[str]
    n_selected: int
    n_available: int
    dropped_correlated: list[DroppedFeature]
    ga: Optional[GASummary] = None
    hyperparams: dict[str, Any]
    hyperparams_all: Optional[dict[str, Any]] = None
    hyperparams_source: Literal["defaults", "optuna"]
    cv: CVResult
    importance: list[Importance]
    shap: ShapMeta
    training: dict[str, Any]
    limitations: list[str]
    trust: Trust


# --- backtest -------------------------------------------------------------------------------------
class Scores(BaseModel):
    r2: Optional[float] = None
    spearman: Optional[float] = None
    capture20: Optional[float] = None


class BacktestMetrics(BaseModel):
    model: Scores
    persistence: Scores
    random_capture20: float


class ScatterPoint(BaseModel):
    path: str
    actual: float
    predicted: float


class LiftPoint(BaseModel):
    x: float
    random: float
    model: Optional[float] = None
    persistence: Optional[float] = None
    perfect: Optional[float] = None


class Miss(BaseModel):
    path: str
    actual: float
    predicted: float
    last_year: float
    driver: Optional[str] = None
    driver_effect: Optional[float] = None


class Misses(BaseModel):
    under: list[Miss]
    over: list[Miss]


class Backtest(BaseModel):
    available: bool
    reason: Optional[str] = None
    train_snapshot: Optional[str] = None
    score_snapshot: Optional[str] = None
    truth_window: Optional[list[str]] = None
    n_train_rows: Optional[int] = None
    n_rows: Optional[int] = None
    selected_features: Optional[list[str]] = None
    metrics: Optional[BacktestMetrics] = None
    headline: Optional[str] = None
    scatter: list[ScatterPoint] = []
    lift: list[LiftPoint] = []
    misses: Optional[Misses] = None
    hyperparams: Optional[dict[str, Any]] = None


# --- compare ----------------------------------------------------------------------------------------
class RankMove(BaseModel):
    path: str
    band_a: Optional[Band] = None
    band_b: Optional[Band] = None
    percentile_a: Optional[float] = None
    percentile_b: Optional[float] = None
    predicted_a: Optional[float] = None
    predicted_b: Optional[float] = None
    delta: Optional[float] = None


class FileComparison(BaseModel):
    n_common: int
    rank_correlation: Optional[float] = None
    moved_up: list[RankMove]
    moved_down: list[RankMove]
    new_hotspots: list[RankMove]
    resolved: list[RankMove]


class CompareSide(BaseModel):
    analysis: AnalysisOut
    model: Optional[ModelCard] = None
    backtest: Optional[Backtest] = None


class CompareOut(BaseModel):
    a: CompareSide
    b: CompareSide
    same_repo: bool
    files: Optional[FileComparison] = None


# --- research ---------------------------------------------------------------------------------------
class ResearchArm(BaseModel):
    key: str
    label: str
    description: str


class ResearchRepo(BaseModel):
    name: str
    language: str
    url: str
    n_rows: int
    n_features: int
    r2: dict[str, Optional[float]]
    spearman: dict[str, Optional[float]]
    capture20: dict[str, Optional[float]]
    winner: str
    ga_wins: bool
    ga_features: list[str]
    ga_k: float
    screened: list[str]
    fold_r2: dict[str, list[Optional[float]]]


class WinCount(BaseModel):
    arm: str
    ga_wins: int
    ga_losses: int
    ties: int
    mean_diff: float


class AblationRow(BaseModel):
    name: str
    language: str
    r2: dict[str, Optional[float]]
    best: str


class SensitivityRow(BaseModel):
    name: str
    language: str
    settings: dict[str, dict[str, Optional[float]]]   # key -> {r2, k}


class Heatmap(BaseModel):
    features: list[str]
    labels: list[str]
    categories: list[str]
    repos: list[str]
    matrix: list[list[int]]
    frequency: list[int]


class Research(BaseModel):
    arms: list[ResearchArm]
    repos: list[ResearchRepo]
    mean_r2: dict[str, float]
    median_r2: dict[str, float]
    mean_spearman: dict[str, float]
    mean_capture20: dict[str, float]
    wins: list[WinCount]
    best_counts: dict[str, int]
    mean_ga_k: float
    mean_features_available: float
    ablation_arms: list[ResearchArm]
    ablation: list[AblationRow]
    ablation_mean: dict[str, float]
    ablation_best_counts: dict[str, int]
    sensitivity_settings: list[ResearchArm]
    sensitivity: list[SensitivityRow]
    sensitivity_mean: dict[str, dict[str, float]]
    heatmap: Heatmap
    protocol: dict[str, Any]
    missing: list[str]
