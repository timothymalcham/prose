"""NLP infrastructure backed by spaCy and curated transparent lexicons."""

from prose_engine.nlp.pipeline import (
    ParagraphSpan,
    ParsedDocument,
    count_syllables,
    load_spacy_pipeline,
    parse_document,
)

__all__ = [
    "ParagraphSpan",
    "ParsedDocument",
    "count_syllables",
    "load_spacy_pipeline",
    "parse_document",
]
