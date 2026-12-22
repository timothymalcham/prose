"""Document input and hierarchical text metadata schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from prose_engine.models.goals import Genre, SectionGoalOverride, TextFunction


class HierarchyLevel(StrEnum):
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SECTION = "section"
    CHAPTER = "chapter"
    MANUSCRIPT = "manuscript"


class WritingMode(StrEnum):
    """Writing modality affects syntax and lexical distributions."""

    DRAFT = "draft"
    REVISION = "revision"
    POLISHED = "polished"
    OUTLINE_NOTES = "outline_notes"
    FREEWRITE = "freewrite"


class DocumentMetadata(BaseModel):
    """Contextual metadata enabling valid longitudinal and cross-context comparison."""

    project_id: str = "default"
    document_id: str | None = None
    title: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    genre: Genre | None = None
    text_function: TextFunction = TextFunction.GENERAL
    pov_character: str | None = None
    narrator: str | None = None
    writing_mode: WritingMode = WritingMode.DRAFT
    chapter_number: int | None = None
    section_goal_override: SectionGoalOverride | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class SectionInput(BaseModel):
    """Optional explicit subsection/scene within a larger chapter or manuscript."""

    title: str = ""
    text: str
    text_function: TextFunction = TextFunction.GENERAL
    pov_character: str | None = None
    goal_override: SectionGoalOverride | None = None


class DocumentInput(BaseModel):
    """Input payload for analysis."""

    text: str
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    sections: list[SectionInput] | None = None
