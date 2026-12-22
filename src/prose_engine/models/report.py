"""Analysis report and writer understanding output schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import Observation
from prose_engine.models.goals import WriterGoalProfile
from prose_engine.models.metrics import HierarchicalAnalysis
from prose_engine.models.profile import FeatureEvolution, StylisticMode, VoiceSignatureSummary


class SelfBaselineDelta(BaseModel):
    feature_key: str
    current_value: float
    writer_median: float
    writer_iqr: float
    robust_z: float
    percentile: float
    context_scope: str  # "global" or e.g. "text_function:action"
    status: str  # "within_typical", "elevated", "lowered", "notable_departure"


class ReferenceBandPosition(BaseModel):
    feature_key: str
    current_value: float
    reference_genre: str
    band_low: float
    typical_low: float
    typical_high: float
    band_high: float
    position: str  # "below_band", "low_typical", "within_typical", "high_typical", "above_band"


class GoalFitAssessment(BaseModel):
    dimension: str
    goal_aspect: str
    alignment: str  # "aligned", "tension", "tradeoff", "not_applicable"
    detail: str
    measured: dict[str, Any] = Field(default_factory=dict)


class BaselineComparison(BaseModel):
    """Results of all three simultaneous baselines: self, goal, and reference."""

    self_deltas: list[SelfBaselineDelta] = Field(default_factory=list)
    goal_assessments: list[GoalFitAssessment] = Field(default_factory=list)
    reference_positions: list[ReferenceBandPosition] = Field(default_factory=list)
    anomaly_score: float | None = None
    is_baseline_outlier: bool = False
    outlier_contributing_features: list[str] = Field(default_factory=list)
    matched_stylistic_mode: str | None = None
    voice_distance_from_self: float | None = None


class MeasurementBoundaries(BaseModel):
    """Explicit statement of what the engine can and cannot claim."""

    can_measure: list[str] = Field(
        default_factory=lambda: [
            "Surface mechanics and internal naming consistency (with dialect controls)",
            "Lexical diversity, frequency distributions, and local repetition",
            "Syntactic depth, dependency distance, noun-phrase density, and fragmentation",
            "Entity continuity, connective patterns, and candidate pronoun ambiguity",
            "Longitudinal shifts, recurring stylistic modes, and deviations from your own baseline",
        ]
    )
    cannot_determine: list[str] = Field(
        default_factory=lambda: [
            "Whether a metaphor is beautiful or emotionally profound",
            "Whether an unconventional stylistic choice is artistic genius",
            "Whether a passage will resonate culturally or commercially",
            "Absolute 'literary quality' independent of reader, genre, and purpose",
        ]
    )


class AnalysisReport(BaseModel):
    """Full structured output of analyzing a piece of prose."""

    document_id: str
    writer_id: str | None = None
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: DocumentMetadata
    effective_goal: WriterGoalProfile
    hierarchy: HierarchicalAnalysis
    baselines: BaselineComparison
    observations: list[Observation] = Field(default_factory=list)
    longitudinal_highlights: list[FeatureEvolution] = Field(default_factory=list)
    voice_summary: VoiceSignatureSummary | None = None
    boundaries: MeasurementBoundaries = Field(default_factory=MeasurementBoundaries)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)


class WriterUnderstanding(BaseModel):
    """Synthesized view of what the engine has learned about a writer so far."""

    writer_id: str
    goal_profile: WriterGoalProfile
    document_count: int
    total_words_analyzed: int
    projects: list[str] = Field(default_factory=list)
    stable_signatures: list[FeatureEvolution] = Field(default_factory=list)
    controlled_ranges: list[FeatureEvolution] = Field(default_factory=list)
    recent_experiments: list[FeatureEvolution] = Field(default_factory=list)
    possible_regressions: list[FeatureEvolution] = Field(default_factory=list)
    stylistic_modes: list[StylisticMode] = Field(default_factory=list)
    voice_signature: VoiceSignatureSummary = Field(default_factory=VoiceSignatureSummary)
    protected_features: list[dict[str, str]] = Field(default_factory=list)
    goal_alignment_summary: list[GoalFitAssessment] = Field(default_factory=list)
    narrative_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)
