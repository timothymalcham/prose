"""spaCy NLP pipeline management and parsed document wrapper."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

_PIPELINE_LOCK = threading.Lock()
_PIPELINE_CACHE: dict[str, Language] = {}

_DIALOGUE_PATTERN = re.compile(r'(["“][^"”\n]{2,}["”])')
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def load_spacy_pipeline(model_name: str = "en_core_web_sm") -> Language:
    """Load and cache a spaCy pipeline (thread-safe).

    Raises a clear RuntimeError with installation instructions if the requested
    spaCy model is not installed.
    """
    with _PIPELINE_LOCK:
        if model_name in _PIPELINE_CACHE:
            return _PIPELINE_CACHE[model_name]
        try:
            nlp = spacy.load(model_name)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. "
                f"Install it with: python -m spacy download {model_name}"
            ) from exc
        if "sentencizer" not in nlp.pipe_names and "parser" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        _PIPELINE_CACHE[model_name] = nlp
        return nlp


def count_syllables(word: str) -> int:
    """Deterministic English syllable estimator for rhythm/cadence proxies."""
    cleaned = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not cleaned:
        return 0
    if len(cleaned) <= 3:
        return 1
    if cleaned.endswith("e") and not cleaned.endswith(("le", "ye", "ee")):
        cleaned = cleaned[:-1]
    groups = _VOWEL_GROUP_RE.findall(cleaned)
    count = len(groups)
    if cleaned.endswith("le") and len(cleaned) > 2 and cleaned[-3] not in "aeiouy":
        count += 1
    return max(1, count)


@dataclass
class ParagraphSpan:
    index: int
    start_char: int
    end_char: int
    text: str
    sentences: list[Span] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """Shared parsed representation passed across all 10 dimension analyzers."""

    text: str
    doc: Doc
    sentences: list[Span]
    paragraphs: list[ParagraphSpan]
    dialogue_char_ranges: list[tuple[int, int]]
    word_tokens: list[Token]
    alpha_tokens: list[Token]

    def is_char_in_dialogue(self, char_idx: int) -> bool:
        for start, end in self.dialogue_char_ranges:
            if start <= char_idx < end:
                return True
        return False

    def is_sentence_dialogue(self, sent: Span) -> bool:
        if not self.dialogue_char_ranges:
            return False
        overlap = 0
        sent_len = max(1, sent.end_char - sent.start_char)
        for start, end in self.dialogue_char_ranges:
            lo = max(sent.start_char, start)
            hi = min(sent.end_char, end)
            if hi > lo:
                overlap += hi - lo
        return (overlap / sent_len) >= 0.45

    def paragraph_index_for_char(self, char_idx: int) -> int:
        for para in self.paragraphs:
            if para.start_char <= char_idx <= para.end_char:
                return para.index
        return max(0, len(self.paragraphs) - 1)


def parse_document(text: str, model_name: str = "en_core_web_sm") -> ParsedDocument:
    """Parse raw prose into a ParsedDocument with paragraph and dialogue alignment."""
    nlp = load_spacy_pipeline(model_name)
    normalized = text.replace("\r\n", "\n")
    doc = nlp(normalized)
    sentences = [s for s in doc.sents if s.text.strip()]

    # Split paragraphs while preserving exact character offsets
    paragraphs: list[ParagraphSpan] = []
    cursor = 0
    raw_blocks = re.split(r"(\n\s*\n+)", normalized)
    para_idx = 0
    for block in raw_blocks:
        start = cursor
        end = cursor + len(block)
        cursor = end
        if block.strip():
            paragraphs.append(
                ParagraphSpan(
                    index=para_idx,
                    start_char=start,
                    end_char=end,
                    text=block,
                )
            )
            para_idx += 1

    if not paragraphs and normalized.strip():
        paragraphs.append(
            ParagraphSpan(index=0, start_char=0, end_char=len(normalized), text=normalized)
        )

    # Assign each sentence to its paragraph
    for sent in sentences:
        assigned = False
        mid = (sent.start_char + sent.end_char) // 2
        for para in paragraphs:
            if para.start_char <= mid <= para.end_char:
                para.sentences.append(sent)
                assigned = True
                break
        if not assigned and paragraphs:
            paragraphs[-1].sentences.append(sent)

    dialogue_ranges = [(m.start(), m.end()) for m in _DIALOGUE_PATTERN.finditer(normalized)]
    word_tokens = [t for t in doc if not t.is_space and not t.is_punct]
    alpha_tokens = [t for t in doc if t.is_alpha]

    return ParsedDocument(
        text=normalized,
        doc=doc,
        sentences=sentences,
        paragraphs=paragraphs,
        dialogue_char_ranges=dialogue_ranges,
        word_tokens=word_tokens,
        alpha_tokens=alpha_tokens,
    )
