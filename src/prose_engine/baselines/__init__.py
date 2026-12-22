"""Three simultaneous comparison baselines: self, goal-fit, and reference bands."""

from prose_engine.baselines.goal_fit import evaluate_goal_fit
from prose_engine.baselines.reference import (
    FeatureBand,
    evaluate_reference_bands,
    get_reference_bands,
)
from prose_engine.baselines.self_baseline import TRACKED_SELF_FEATURES, evaluate_self_baseline

__all__ = [
    "FeatureBand",
    "TRACKED_SELF_FEATURES",
    "evaluate_goal_fit",
    "evaluate_reference_bands",
    "evaluate_self_baseline",
    "get_reference_bands",
]
