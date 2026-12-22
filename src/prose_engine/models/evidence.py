"""Evidence hierarchy, intentionality verdicts, and observation schemas.

Implements the five-tier evidence hierarchy rather than a scalar quality score:
  1. HIGH_CONSTRAINT — probable unintended surface/mechanical or consistency errors
  2. STRONG_EMPIRICAL_TENDENCY — processing load, ambiguity, or cohesion disruptions
  3. GOAL_CONDITIONED_CONVENTION — patterns meaningful only relative to writer goals
  4. VOICE_BEARING_AESTHETIC — distinctive stylistic devices that must not be normalized
  5. WEAK_OR_CONTESTED — aesthetic/literary judgments where the engine must abstain
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EvidenceClass(StrEnum):
    """Degree and source of evidential constraint for an observation."""

    HIGH_CONSTRAINT = "high_constraint"
    STRONG_EMPIRICAL_TENDENCY = "strong_empirical_tendency"
    GOAL_CONDITIONED_CONVENTION = "goal_conditioned_convention"
    VOICE_BEARING_AESTHETIC = "voice_bearing_aesthetic"
    WEAK_OR_CONTESTED = "weak_or_contested"


class IntentionalityVerdict(StrEnum):
    """Adjudicated judgment of whether a pattern appears unintended or deliberate."""

    LIKELY_UNINTENDED = "likely_unintended"
    INTENTIONAL = "intentional"
    UNCERTAIN = "uncertain"


class FeatureTrajectoryLabel(StrEnum):
    """Longitudinal interpretation of how a stylistic feature behaves for a writer."""

    STABLE_SIGNATURE = "stable_signature"
    CONTROLLED_RANGE = "controlled_range"
    RECENT_EXPERIMENT = "recent_experiment"
    POSSIBLE_REGRESSION = "possible_regression"
    INSUFFICIENT_DATA = "insufficient_data"


class TextSpan(BaseModel):
    """Pointer to a concrete span in a text, with optional excerpt."""

    start_char: int
    end_char: int
    sentence_index: int | None = None
    paragraph_index: int | None = None
    excerpt: str | None = None


class EvidenceSignal(BaseModel):
    """Individual factor contributing to intentionality adjudication."""

    factor: str
    direction: str  # "supports_unintended" | "supports_intentional" | "neutral"
    weight: float = Field(ge=0.0, le=1.0)
    detail: str


class Observation(BaseModel):
    """A single evidenced, non-generative observation rendered for the writer.

    Never collapses prose into a scalar quality score; always preserves the
    evidence class, intentionality verdict, confidence, concrete spans, and
    stylistic tradeoffs.
    """

    id: str
    dimension: str
    pattern_key: str
    evidence_class: EvidenceClass
    intentionality: IntentionalityVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    title: str
    summary: str
    tradeoffs: list[str] = Field(default_factory=list)
    evidence_signals: list[EvidenceSignal] = Field(default_factory=list)
    measured_values: dict[str, Any] = Field(default_factory=dict)
    baseline_context: dict[str, Any] = Field(default_factory=dict)
    spans: list[TextSpan] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    protected_by_writer: bool = False
    priority_score: float = Field(default=0.5, ge=0.0, le=1.0)
