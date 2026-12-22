"""Writer intent, audience, register, dialect, and goal profiles.

Goals are treated as communicative constraints and preferences rather than
statistical centroids to conform to. Writers can start from curated presets or
construct fine-grained profiles, override goals per scene/section, and protect
voice features from automatic normalization.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class WriterExperience(StrEnum):
    NEW_WRITER = "new_writer"
    DEVELOPING = "developing"
    EXPERIENCED = "experienced"
    PROFESSIONAL = "professional"
    ACADEMIC_RESEARCHER = "academic_researcher"


class WriterAmbition(StrEnum):
    PERSONAL_EXPRESSION = "personal_expression"
    SKILL_BUILDING = "skill_building"
    TRADITIONAL_PUBLICATION = "traditional_publication"
    INDIE_PUBLICATION = "indie_publication"
    ACADEMIC_DISSERTATION = "academic_dissertation"
    SCHOLARLY_PUBLICATION = "scholarly_publication"
    PROFESSIONAL_COMMUNICATION = "professional_communication"


class Genre(StrEnum):
    YA_FANTASY = "ya_fantasy"
    ADULT_FANTASY = "adult_fantasy"
    LITERARY_FICTION = "literary_fiction"
    MIDDLE_GRADE = "middle_grade"
    THRILLER_MYSTERY = "thriller_mystery"
    SCI_FI = "sci_fi"
    HISTORICAL_FICTION = "historical_fiction"
    ACADEMIC_HISTORY = "academic_history"
    ACADEMIC_GENERAL = "academic_general"
    TECHNICAL_NONFICTION = "technical_nonfiction"
    PERSONAL_ESSAY = "personal_essay"
    JOURNALISM = "journalism"
    GENERAL_FICTION = "general_fiction"
    GENERAL_NONFICTION = "general_nonfiction"


class AudienceAge(StrEnum):
    CHILDREN = "children"
    MIDDLE_GRADE = "middle_grade"
    YOUNG_ADULT = "young_adult"
    GENERAL_ADULT = "general_adult"
    SPECIALIST_ADULT = "specialist_adult"


class ReadingExpertise(StrEnum):
    ACCESSIBLE = "accessible"
    GENERAL = "general"
    EXPERIENCED_GENRE = "experienced_genre"
    LITERARY_ADVANCED = "literary_advanced"
    ACADEMIC_SPECIALIST = "academic_specialist"


class CommunicativePurpose(StrEnum):
    ENTERTAIN_IMMERSE = "entertain_immerse"
    AESTHETIC_EXPLORATION = "aesthetic_exploration"
    PERSUADE_ARGUE = "persuade_argue"
    INFORM_EXPLAIN = "inform_explain"
    HISTORICAL_ANALYSIS = "historical_analysis"
    REFLECT_MEMOIR = "reflect_memoir"


class NarrativeDistance(StrEnum):
    CLOSE_INTIMATE = "close_intimate"
    MODERATE = "moderate"
    DISTANT_OMNISCIENT = "distant_omniscient"
    IMPERSONAL_ANALYTICAL = "impersonal_analytical"


class PacePreference(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    MEASURED = "measured"
    DELIBERATELY_SLOW = "deliberately_slow"


class Conspicuousness(StrEnum):
    """Whether prose aims to disappear behind story/argument or draw attention."""

    TRANSPARENT = "transparent"
    BALANCED = "balanced"
    FOREGROUNDED = "foregrounded"


class RegisterPeriod(StrEnum):
    CONTEMPORARY = "contemporary"
    LIGHTLY_HISTORICAL = "lightly_historical"
    HISTORICAL_ARCHAIC = "historical_archaic"
    FORMAL_TIMELESS = "formal_timeless"


class DialectVariety(StrEnum):
    """Explicit dialect policy to avoid mislabeling community grammar as error."""

    STANDARD_US = "standard_us"
    STANDARD_UK = "standard_uk"
    STANDARD_INTERNATIONAL = "standard_international"
    REGIONAL_COLLOQUIAL = "regional_colloquial"
    AAVE = "aave"
    SCOTS_NORTHERN = "scots_northern"
    WORLD_ENGLISH = "world_english"
    CONSTRUCTED_FANTASY = "constructed_fantasy"
    CUSTOM = "custom"


class TextFunction(StrEnum):
    """Local communicative role of a scene, chapter, or passage."""

    GENERAL = "general"
    ACTION = "action"
    REFLECTION = "reflection"
    EXPOSITION = "exposition"
    DIALOGUE_HEAVY = "dialogue_heavy"
    INTERIOR_MONOLOGUE = "interior_monologue"
    ARGUMENT = "argument"
    EVIDENCE_ANALYSIS = "evidence_analysis"
    DESCRIPTION = "description"
    TRANSITION = "transition"


class ProtectedFeature(BaseModel):
    """A stylistic feature the writer explicitly protects from normalization."""

    feature_key: str
    reason: str
    scope: str = "global"  # e.g. "global", "dialogue", "narration", "interior_monologue", project_id


class SectionGoalOverride(BaseModel):
    """Optional scene/chapter-level modulation of a writer's overall goals."""

    pace: PacePreference | None = None
    conspicuousness: Conspicuousness | None = None
    exposition_tolerance: float | None = Field(default=None, ge=0.0, le=1.0)
    ambiguity_tolerance: float | None = Field(default=None, ge=0.0, le=1.0)
    dialect: DialectVariety | None = None
    text_function: TextFunction | None = None
    notes: str | None = None


class WriterGoalProfile(BaseModel):
    """Structured representation of who the writer is, who they write for, and
    what communicative effects they intend.
    """

    label: str = "Custom Writing Goal"
    description: str = ""
    experience: WriterExperience = WriterExperience.DEVELOPING
    ambition: WriterAmbition = WriterAmbition.SKILL_BUILDING
    genre: Genre = Genre.GENERAL_FICTION
    audience_age: AudienceAge = AudienceAge.GENERAL_ADULT
    reading_expertise: ReadingExpertise = ReadingExpertise.GENERAL
    purpose: CommunicativePurpose = CommunicativePurpose.ENTERTAIN_IMMERSE
    narrative_distance: NarrativeDistance = NarrativeDistance.MODERATE
    pace: PacePreference = PacePreference.BALANCED
    conspicuousness: Conspicuousness = Conspicuousness.BALANCED
    exposition_tolerance: float = Field(default=0.5, ge=0.0, le=1.0)
    ambiguity_tolerance: float = Field(default=0.4, ge=0.0, le=1.0)
    terminology_tolerance: float = Field(default=0.4, ge=0.0, le=1.0)
    register_period: RegisterPeriod = RegisterPeriod.CONTEMPORARY
    dialect: DialectVariety = DialectVariety.STANDARD_US
    dialogue_dialect: DialectVariety | None = None
    custom_dialect_notes: str | None = None
    protected_features: list[ProtectedFeature] = Field(default_factory=list)

    def with_override(self, override: SectionGoalOverride | None) -> WriterGoalProfile:
        """Return an effective goal profile with section-level overrides applied."""
        if override is None:
            return self
        updates = {}
        if override.pace is not None:
            updates["pace"] = override.pace
        if override.conspicuousness is not None:
            updates["conspicuousness"] = override.conspicuousness
        if override.exposition_tolerance is not None:
            updates["exposition_tolerance"] = override.exposition_tolerance
        if override.ambiguity_tolerance is not None:
            updates["ambiguity_tolerance"] = override.ambiguity_tolerance
        if override.dialect is not None:
            updates["dialect"] = override.dialect
        return self.model_copy(update=updates)

    def is_standard_edited_english(self) -> bool:
        """Whether standard edited English mechanics constraints strictly apply."""
        return self.dialect in {
            DialectVariety.STANDARD_US,
            DialectVariety.STANDARD_UK,
            DialectVariety.STANDARD_INTERNATIONAL,
        }


class GoalPresets:
    """Curated, modifiable starting goal profiles for common writer archetypes."""

    @staticmethod
    def ya_fantasy(
        experience: WriterExperience = WriterExperience.NEW_WRITER,
        ambition: WriterAmbition = WriterAmbition.TRADITIONAL_PUBLICATION,
        pace: PacePreference = PacePreference.FAST,
    ) -> WriterGoalProfile:
        return WriterGoalProfile(
            label="YA Fantasy Novel",
            description=(
                "Young Adult fantasy aiming for engaging momentum, accessible yet vivid "
                "world-building, close emotional POV, and natural dialogue."
            ),
            experience=experience,
            ambition=ambition,
            genre=Genre.YA_FANTASY,
            audience_age=AudienceAge.YOUNG_ADULT,
            reading_expertise=ReadingExpertise.EXPERIENCED_GENRE,
            purpose=CommunicativePurpose.ENTERTAIN_IMMERSE,
            narrative_distance=NarrativeDistance.CLOSE_INTIMATE,
            pace=pace,
            conspicuousness=Conspicuousness.BALANCED,
            exposition_tolerance=0.35,
            ambiguity_tolerance=0.35,
            terminology_tolerance=0.45,
            register_period=RegisterPeriod.CONTEMPORARY,
            dialect=DialectVariety.STANDARD_US,
        )

    @staticmethod
    def academic_history(
        experience: WriterExperience = WriterExperience.ACADEMIC_RESEARCHER,
        ambition: WriterAmbition = WriterAmbition.ACADEMIC_DISSERTATION,
    ) -> WriterGoalProfile:
        return WriterGoalProfile(
            label="Academic Historical Treatise",
            description=(
                "Scholarly historical prose written for academic specialists, balancing "
                "high informational density and explicit historiographical signposting "
                "with clear syntactic attachment and evidence-backed claims."
            ),
            experience=experience,
            ambition=ambition,
            genre=Genre.ACADEMIC_HISTORY,
            audience_age=AudienceAge.SPECIALIST_ADULT,
            reading_expertise=ReadingExpertise.ACADEMIC_SPECIALIST,
            purpose=CommunicativePurpose.HISTORICAL_ANALYSIS,
            narrative_distance=NarrativeDistance.IMPERSONAL_ANALYTICAL,
            pace=PacePreference.MEASURED,
            conspicuousness=Conspicuousness.TRANSPARENT,
            exposition_tolerance=0.9,
            ambiguity_tolerance=0.15,
            terminology_tolerance=0.9,
            register_period=RegisterPeriod.FORMAL_TIMELESS,
            dialect=DialectVariety.STANDARD_INTERNATIONAL,
        )

    @staticmethod
    def literary_fiction(
        experience: WriterExperience = WriterExperience.EXPERIENCED,
        ambition: WriterAmbition = WriterAmbition.TRADITIONAL_PUBLICATION,
    ) -> WriterGoalProfile:
        return WriterGoalProfile(
            label="Voice-Preserving Literary Fiction",
            description=(
                "Literary prose where syntactic rhythm, foregrounded imagery, ambiguity, "
                "and distinctive voice are central aesthetic instruments."
            ),
            experience=experience,
            ambition=ambition,
            genre=Genre.LITERARY_FICTION,
            audience_age=AudienceAge.GENERAL_ADULT,
            reading_expertise=ReadingExpertise.LITERARY_ADVANCED,
            purpose=CommunicativePurpose.AESTHETIC_EXPLORATION,
            narrative_distance=NarrativeDistance.CLOSE_INTIMATE,
            pace=PacePreference.MEASURED,
            conspicuousness=Conspicuousness.FOREGROUNDED,
            exposition_tolerance=0.6,
            ambiguity_tolerance=0.85,
            terminology_tolerance=0.65,
            register_period=RegisterPeriod.CONTEMPORARY,
            dialect=DialectVariety.STANDARD_US,
        )

    @staticmethod
    def middle_grade() -> WriterGoalProfile:
        return WriterGoalProfile(
            label="Middle Grade Fiction",
            description="Accessible, energetic storytelling for middle-grade readers.",
            experience=WriterExperience.DEVELOPING,
            ambition=WriterAmbition.TRADITIONAL_PUBLICATION,
            genre=Genre.MIDDLE_GRADE,
            audience_age=AudienceAge.MIDDLE_GRADE,
            reading_expertise=ReadingExpertise.ACCESSIBLE,
            purpose=CommunicativePurpose.ENTERTAIN_IMMERSE,
            narrative_distance=NarrativeDistance.CLOSE_INTIMATE,
            pace=PacePreference.FAST,
            conspicuousness=Conspicuousness.TRANSPARENT,
            exposition_tolerance=0.25,
            ambiguity_tolerance=0.25,
            terminology_tolerance=0.25,
            register_period=RegisterPeriod.CONTEMPORARY,
            dialect=DialectVariety.STANDARD_US,
        )

    @staticmethod
    def technical_nonfiction() -> WriterGoalProfile:
        return WriterGoalProfile(
            label="Technical Nonfiction",
            description="Clear, structured explanation for practitioners and technical readers.",
            experience=WriterExperience.PROFESSIONAL,
            ambition=WriterAmbition.PROFESSIONAL_COMMUNICATION,
            genre=Genre.TECHNICAL_NONFICTION,
            audience_age=AudienceAge.SPECIALIST_ADULT,
            reading_expertise=ReadingExpertise.ACADEMIC_SPECIALIST,
            purpose=CommunicativePurpose.INFORM_EXPLAIN,
            narrative_distance=NarrativeDistance.IMPERSONAL_ANALYTICAL,
            pace=PacePreference.BALANCED,
            conspicuousness=Conspicuousness.TRANSPARENT,
            exposition_tolerance=0.85,
            ambiguity_tolerance=0.1,
            terminology_tolerance=0.85,
            register_period=RegisterPeriod.CONTEMPORARY,
            dialect=DialectVariety.STANDARD_INTERNATIONAL,
        )

    @staticmethod
    def personal_essay() -> WriterGoalProfile:
        return WriterGoalProfile(
            label="Personal Essay / Creative Nonfiction",
            description="Reflective, voice-driven nonfiction balancing intimacy and argument.",
            experience=WriterExperience.DEVELOPING,
            ambition=WriterAmbition.TRADITIONAL_PUBLICATION,
            genre=Genre.PERSONAL_ESSAY,
            audience_age=AudienceAge.GENERAL_ADULT,
            reading_expertise=ReadingExpertise.GENERAL,
            purpose=CommunicativePurpose.REFLECT_MEMOIR,
            narrative_distance=NarrativeDistance.CLOSE_INTIMATE,
            pace=PacePreference.MEASURED,
            conspicuousness=Conspicuousness.FOREGROUNDED,
            exposition_tolerance=0.65,
            ambiguity_tolerance=0.6,
            terminology_tolerance=0.5,
            register_period=RegisterPeriod.CONTEMPORARY,
            dialect=DialectVariety.STANDARD_US,
        )

    @staticmethod
    def from_natural_description(description: str) -> WriterGoalProfile:
        """Deterministic keyword-based parser to bootstrap a GoalProfile from
        a plain-English statement like 'I'm a new writer writing YA fantasy' or
        'I'm writing a historical treatise for my PhD'.
        """
        lower = description.lower()

        if any(k in lower for k in ("historical treatise", "phd", "dissertation", "monograph", "historiograph")):
            profile = GoalPresets.academic_history()
        elif any(k in lower for k in ("ya ", "young adult", "ya-")) and "fantasy" in lower:
            profile = GoalPresets.ya_fantasy()
        elif "middle grade" in lower or "middle-grade" in lower:
            profile = GoalPresets.middle_grade()
        elif "literary" in lower:
            profile = GoalPresets.literary_fiction()
        elif any(k in lower for k in ("technical", "documentation", "engineering", "tutorial")):
            profile = GoalPresets.technical_nonfiction()
        elif any(k in lower for k in ("essay", "memoir", "creative nonfiction")):
            profile = GoalPresets.personal_essay()
        elif any(k in lower for k in ("academic", "scholarly", "journal", "paper", "thesis")):
            profile = GoalPresets.academic_history().model_copy(
                update={"genre": Genre.ACADEMIC_GENERAL, "label": "Academic Prose"}
            )
        elif "fantasy" in lower:
            profile = GoalPresets.ya_fantasy().model_copy(
                update={
                    "genre": Genre.ADULT_FANTASY,
                    "audience_age": AudienceAge.GENERAL_ADULT,
                    "label": "Fantasy Fiction",
                }
            )
        elif any(k in lower for k in ("thriller", "mystery", "suspense")):
            profile = GoalPresets.ya_fantasy().model_copy(
                update={
                    "genre": Genre.THRILLER_MYSTERY,
                    "audience_age": AudienceAge.GENERAL_ADULT,
                    "pace": PacePreference.FAST,
                    "label": "Thriller / Mystery",
                }
            )
        else:
            profile = WriterGoalProfile(label="Custom Prose Profile")

        updates: dict = {"description": description}

        # Experience detection
        if any(k in lower for k in ("new writer", "beginner", "just starting", "first novel", "novice")):
            updates["experience"] = WriterExperience.NEW_WRITER
        elif any(k in lower for k in ("phd", "doctoral", "professor", "researcher", "historian")):
            updates["experience"] = WriterExperience.ACADEMIC_RESEARCHER
        elif any(k in lower for k in ("experienced", "veteran", "seasoned")):
            updates["experience"] = WriterExperience.EXPERIENCED

        # Ambition detection
        if any(k in lower for k in ("published author", "get published", "traditional pub", "agent")):
            updates["ambition"] = WriterAmbition.TRADITIONAL_PUBLICATION
        elif any(k in lower for k in ("phd", "dissertation", "thesis")):
            updates["ambition"] = WriterAmbition.ACADEMIC_DISSERTATION
        elif any(k in lower for k in ("self-publish", "indie")):
            updates["ambition"] = WriterAmbition.INDIE_PUBLICATION

        # Audience overrides
        if "young adult" in lower or "teens" in lower or "teenager" in lower:
            updates["audience_age"] = AudienceAge.YOUNG_ADULT
        elif "academic" in lower or "scholars" in lower or "committee" in lower:
            updates["audience_age"] = AudienceAge.SPECIALIST_ADULT
            updates["reading_expertise"] = ReadingExpertise.ACADEMIC_SPECIALIST
        elif "children" in lower or "kids" in lower:
            updates["audience_age"] = AudienceAge.CHILDREN
            updates["reading_expertise"] = ReadingExpertise.ACCESSIBLE

        # Pace overrides
        if any(k in lower for k in ("fast-paced", "fast paced", "page-turner", "brisk")):
            updates["pace"] = PacePreference.FAST
        elif any(k in lower for k in ("slow-burn", "meditative", "contemplative")):
            updates["pace"] = PacePreference.DELIBERATELY_SLOW

        # Conspicuousness overrides
        if any(k in lower for k in ("lyrical", "poetic", "ornate", "stylized")):
            updates["conspicuousness"] = Conspicuousness.FOREGROUNDED
        elif any(k in lower for k in ("plain", "transparent", "crisp", "unadorned")):
            updates["conspicuousness"] = Conspicuousness.TRANSPARENT

        return profile.model_copy(update=updates)
