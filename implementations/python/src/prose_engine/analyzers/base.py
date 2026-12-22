"""Shared helpers for dimension analyzers."""

from __future__ import annotations

from spacy.tokens import Span

from prose_engine.models.evidence import TextSpan
from prose_engine.nlp.pipeline import ParsedDocument


def make_span(
    parsed: ParsedDocument,
    start_char: int,
    end_char: int,
    sentence_index: int | None = None,
    max_excerpt_chars: int = 160,
) -> TextSpan:
    """Create a TextSpan with a compact contextual excerpt."""
    excerpt = parsed.text[start_char:end_char].strip()
    if len(excerpt) > max_excerpt_chars:
        excerpt = excerpt[: max_excerpt_chars - 1].rstrip() + "…"
    return TextSpan(
        start_char=start_char,
        end_char=end_char,
        sentence_index=sentence_index,
        paragraph_index=parsed.paragraph_index_for_char(start_char),
        excerpt=excerpt,
    )


def sentence_words(sent: Span) -> list:
    return [t for t in sent if not t.is_space and not t.is_punct]


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default
