"""Writer profile, feedback history, longitudinal evolution, and stylistic modes."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from prose_engine.models.document import DocumentMetadata
from prose_engine.models.evidence import FeatureTrajectoryLabel
from prose_engine.models.goals import ProtectedFeature, WriterGoalProfile
from prose_engine.models.metrics import DimensionSnapshot


class FeedbackAction(StrEnum):
    ACCEPT = "accept"
    DISMISS = "dismiss"
    MARK_INTENTIONAL = "mark_intentional"
    ANNOTATE = "annotate"
    PROTECT_FEATURE = "protect_feature"
    CHANGE_GOAL = "change_goal"


class WriterFeedbackRecord(BaseModel):
    """Feedback captured as preference & interpretation data, never silent rewriting."""

    feedback_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    document_id: str | None = None
    observation_id: str | None = None
    pattern_key: str
    dimension: str
    action: FeedbackAction
    context_function: str = "general"
    note: str | None = None


class DocumentRecord(BaseModel):
    """Persisted record of an analyzed document.

    Privacy-by-design: raw_text is None unless explicitly enabled via
    store_raw_text=True.
    """

    document_id: str
    metadata: DocumentMetadata
    word_count: int
    feature_vector: dict[str, float]
    voice_function_words: dict[str, float] = Field(default_factory=dict)
    voice_pos_trigrams: dict[str, float] = Field(default_factory=dict)
    voice_punctuation: dict[str, float] = Field(default_factory=dict)
    recurring_motifs: dict[str, int] = Field(default_factory=dict)
    dialogue_feature_vector: dict[str, float] | None = None
    narration_feature_vector: dict[str, float] | None = None
    snapshot_summary: DimensionSnapshot | None = None
    raw_text: str | None = None  # Opt-in only


class FeatureEvolution(BaseModel):
    """Longitudinal trajectory of a single feature for a writer."""

    feature_key: str
    trajectory_label: FeatureTrajectoryLabel
    sample_count: int
    current_value: float
    historical_median: float
    historical_iqr: float
    trend_slope: float = 0.0
    trend_spearman_r: float = 0.0
    change_point_indices: list[int] = Field(default_factory=list)
    by_context_medians: dict[str, float] = Field(default_factory=dict)
    interpretation: str = ""


class StylisticMode(BaseModel):
    """An unsupervised cluster discovered in the writer's own corpus."""

    mode_id: str
    label: str
    document_ids: list[str] = Field(default_factory=list)
    dominant_functions: list[str] = Field(default_factory=list)
    distinguishing_features: dict[str, float] = Field(default_factory=dict)
    centroid: dict[str, float] = Field(default_factory=dict)


class VoiceSignatureSummary(BaseModel):
    """Topic-resistant summary of a writer's recurring idiolect."""

    document_count: int = 0
    cross_topic_stability: float | None = None  # 0..1 stability across projects/genres
    distinctive_function_words: list[str] = Field(default_factory=list)
    distinctive_pos_motifs: list[str] = Field(default_factory=list)
    signature_features: list[str] = Field(default_factory=list)
    punctuation_habits: dict[str, float] = Field(default_factory=dict)


class WriterProfile(BaseModel):
    """Persistent evolving model of a single writer (strictly isolated per writer)."""

    writer_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    goal_profile: WriterGoalProfile = Field(default_factory=WriterGoalProfile)
    store_raw_text: bool = False  # Privacy-first default
    protected_features: list[ProtectedFeature] = Field(default_factory=list)
    documents: list[DocumentRecord] = Field(default_factory=list)
    feedback_history: list[WriterFeedbackRecord] = Field(default_factory=list)
    pattern_threshold_adjustments: dict[str, float] = Field(default_factory=dict)
    pattern_priority_adjustments: dict[str, float] = Field(default_factory=dict)
    feature_evolutions: dict[str, FeatureEvolution] = Field(default_factory=dict)
    stylistic_modes: list[StylisticMode] = Field(default_factory=list)
    voice_signature: VoiceSignatureSummary = Field(default_factory=VoiceSignatureSummary)
    extra: dict[str, Any] = Field(default_factory=dict)

    def all_protected_features(self) -> list[ProtectedFeature]:
        """Combine profile-level and goal-level protected features."""
        seen: set[tuple[str, str]] = set()
        merged: list[ProtectedFeature] = []
        for pf in [*self.protected_features, *self.goal_profile.protected_features]:
            key = (pf.feature_key, pf.scope)
            if key not in seen:
                seen.add(key)
                merged.append(pf)
        return merged

    def is_feature_protected(self, feature_key: str, context: str = "global") -> bool:
        for pf in self.all_protected_features():
            if pf.feature_key == feature_key and pf.scope in {"global", context}:
                return True
        return False
