"""Ten interpretable prose dimension analyzers and hierarchical runner."""

from prose_engine.analyzers.cohesion import analyze_cohesion
from prose_engine.analyzers.discourse import analyze_discourse
from prose_engine.analyzers.foregrounding import analyze_foregrounding
from prose_engine.analyzers.lexical import analyze_lexical
from prose_engine.analyzers.narrative import analyze_narrative
from prose_engine.analyzers.register import analyze_register
from prose_engine.analyzers.rhythm import analyze_rhythm
from prose_engine.analyzers.runner import analyze_snapshot, run_hierarchical_analysis
from prose_engine.analyzers.surface import analyze_surface
from prose_engine.analyzers.syntax import analyze_syntax
from prose_engine.analyzers.voice import analyze_voice

__all__ = [
    "analyze_cohesion",
    "analyze_discourse",
    "analyze_foregrounding",
    "analyze_lexical",
    "analyze_narrative",
    "analyze_register",
    "analyze_rhythm",
    "analyze_snapshot",
    "analyze_surface",
    "analyze_syntax",
    "analyze_voice",
    "run_hierarchical_analysis",
]
