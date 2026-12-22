"""Structured measurement schemas for all 10 prose dimensions.

Preserves underlying distributions, feature vectors, and concrete span instances
rather than collapsing prose into opaque scalar quality ratings.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from prose_engine.models.evidence import TextSpan


class SurfaceIssueInstance(BaseModel):
    kind: str  # "duplicate_token", "malformed_punctuation", "naming_inconsistency", "agreement_mismatch"
    detail: str
    span: TextSpan
    confidence: float = Field(ge=0.0, le=1.0)
    dialect_sensitive: bool = False


class SurfaceMetrics(BaseModel):
    word_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    duplicate_word_count: int = 0
    malformed_punctuation_count: int = 0
    naming_inconsistency_count: int = 0
    agreement_mismatch_count: int = 0
    total_surface_flags_per_1k_words: float = 0.0
    issues: list[SurfaceIssueInstance] = Field(default_factory=list)


class LexicalMetrics(BaseModel):
    unique_lemma_count: int = 0
    type_token_ratio: float = 0.0
    mattr: float = 0.0  # Moving-Average Type-Token Ratio (length-independent)
    mtld: float = 0.0  # Measure of Textual Lexical Diversity
    mean_word_length: float = 0.0
    mean_frequency_rank_proxy: float = 0.0  # 0..1 where higher = rarer/more sophisticated
    rare_content_word_ratio: float = 0.0
    function_word_ratio: float = 0.0
    content_word_density: float = 0.0
    abstract_suffix_ratio: float = 0.0  # nominalizations / abstract morphology
    concreteness_proxy: float = 0.0  # 0..1 sensory/concrete balance
    terminology_concentration: float = 0.0
    local_lemma_repetition_rate: float = 0.0
    top_repeated_lemmas: dict[str, int] = Field(default_factory=dict)
    repeated_lemma_spans: list[TextSpan] = Field(default_factory=list)


class SyntaxMetrics(BaseModel):
    mean_sentence_length: float = 0.0
    median_sentence_length: float = 0.0
    sentence_length_iqr: float = 0.0
    sentence_length_p90: float = 0.0
    mean_dependency_distance: float = 0.0
    max_dependency_distance: float = 0.0
    mean_parse_tree_depth: float = 0.0
    subordination_ratio: float = 0.0
    coordination_ratio: float = 0.0
    clauses_per_sentence: float = 0.0
    embedded_heavy_sentence_ratio: float = 0.0  # long sentences with >=2 embedded clauses
    mean_noun_phrase_length: float = 0.0
    complex_noun_phrase_ratio: float = 0.0  # NPs with >=3 modifiers
    passive_voice_ratio: float = 0.0
    fragment_count: int = 0
    fragment_ratio: float = 0.0
    fragment_spans: list[TextSpan] = Field(default_factory=list)
    heavy_embedding_spans: list[TextSpan] = Field(default_factory=list)
    complex_np_spans: list[TextSpan] = Field(default_factory=list)


class AmbiguousPronounInstance(BaseModel):
    pronoun: str
    candidate_antecedents: list[str]
    span: TextSpan
    confidence: float = Field(ge=0.0, le=1.0)


class CohesionMetrics(BaseModel):
    adjacent_lemma_overlap: float = 0.0
    global_lexical_cohesion: float = 0.0
    entity_continuity_ratio: float = 0.0
    paragraph_boundary_overlap: float = 0.0
    connective_density_per_100_words: float = 0.0
    connective_diversity: float = 0.0
    ambiguous_pronoun_count: int = 0
    ambiguous_pronoun_rate_per_100_sents: float = 0.0
    ambiguous_pronouns: list[AmbiguousPronounInstance] = Field(default_factory=list)


class DiscourseMetrics(BaseModel):
    mean_paragraph_sentences: float = 0.0
    mean_paragraph_words: float = 0.0
    paragraph_length_cv: float = 0.0
    explicit_paragraph_transition_ratio: float = 0.0
    causal_connective_rate: float = 0.0
    contrastive_connective_rate: float = 0.0
    additive_connective_rate: float = 0.0
    temporal_connective_rate: float = 0.0
    hedging_epistemic_rate: float = 0.0
    evidence_citation_marker_rate: float = 0.0
    thematic_progression_continuity: float = 0.0


class RhythmMetrics(BaseModel):
    sentence_length_cv: float = 0.0
    sentence_length_autocorrelation: float = 0.0
    short_sentence_ratio: float = 0.0  # <= 8 words
    long_sentence_ratio: float = 0.0  # >= 28 words
    mean_words_between_punctuation: float = 0.0
    mean_syllables_per_word: float = 0.0
    polysyllabic_word_ratio: float = 0.0
    parallelism_anaphora_count: int = 0
    parallelism_ratio: float = 0.0
    sentence_length_sequence: list[int] = Field(default_factory=list)
    parallel_spans: list[TextSpan] = Field(default_factory=list)


class ForegroundingMetrics(BaseModel):
    unusual_collocation_rate: float = 0.0
    polysyndeton_count: int = 0
    sentence_initial_conjunction_ratio: float = 0.0
    marked_inversion_count: int = 0
    recurring_motif_count: int = 0
    recurring_motifs: dict[str, int] = Field(default_factory=dict)
    foregrounding_density: float = 0.0
    notable_spans: list[TextSpan] = Field(default_factory=list)


class NarrativeMetrics(BaseModel):
    dialogue_char_ratio: float = 0.0
    dialogue_sentence_ratio: float = 0.0
    past_tense_ratio: float = 0.0
    present_tense_ratio: float = 0.0
    progressive_aspect_ratio: float = 0.0
    first_person_ratio: float = 0.0
    second_person_ratio: float = 0.0
    third_person_ratio: float = 0.0
    action_verb_ratio: float = 0.0
    stative_copula_ratio: float = 0.0
    modifier_to_verb_ratio: float = 0.0  # description vs action proxy


class RegisterMetrics(BaseModel):
    """Biber-inspired multidimensional register coordinates (interpretable z-like axes)."""

    informational_vs_involved: float = 0.0  # + = informational/dense, - = involved/interactive
    narrative_vs_expository: float = 0.0  # + = narrative, - = expository
    explicit_vs_situated: float = 0.0  # + = explicit reference, - = situated/deictic
    abstract_vs_concrete: float = 0.0  # + = abstract/nominal, - = concrete/verbal
    nominalization_per_100_words: float = 0.0
    contraction_per_100_words: float = 0.0
    question_exclamation_ratio: float = 0.0


class VoiceMetrics(BaseModel):
    """Topic-resistant stylometric representation for idiolect & voice modeling."""

    function_word_profile: dict[str, float] = Field(default_factory=dict)
    pos_trigram_profile: dict[str, float] = Field(default_factory=dict)
    punctuation_profile: dict[str, float] = Field(default_factory=dict)
    sentence_opening_pos_profile: dict[str, float] = Field(default_factory=dict)
    semicolon_per_1k_words: float = 0.0
    emdash_per_1k_words: float = 0.0
    parenthetical_per_1k_words: float = 0.0
    colon_per_1k_words: float = 0.0


class DimensionSnapshot(BaseModel):
    """Complete 10-dimension measurement snapshot for a unit of text."""

    surface: SurfaceMetrics = Field(default_factory=SurfaceMetrics)
    lexical: LexicalMetrics = Field(default_factory=LexicalMetrics)
    syntax: SyntaxMetrics = Field(default_factory=SyntaxMetrics)
    cohesion: CohesionMetrics = Field(default_factory=CohesionMetrics)
    discourse: DiscourseMetrics = Field(default_factory=DiscourseMetrics)
    rhythm: RhythmMetrics = Field(default_factory=RhythmMetrics)
    foregrounding: ForegroundingMetrics = Field(default_factory=ForegroundingMetrics)
    narrative: NarrativeMetrics = Field(default_factory=NarrativeMetrics)
    register_profile: RegisterMetrics = Field(default_factory=RegisterMetrics)
    voice: VoiceMetrics = Field(default_factory=VoiceMetrics)

    def to_feature_vector(self) -> dict[str, float]:
        """Flatten core interpretable numeric metrics into a named dictionary for ML."""
        return {
            "surface.flags_per_1k": self.surface.total_surface_flags_per_1k_words,
            "lexical.mattr": self.lexical.mattr,
            "lexical.mtld": self.lexical.mtld,
            "lexical.mean_word_length": self.lexical.mean_word_length,
            "lexical.rare_word_ratio": self.lexical.rare_content_word_ratio,
            "lexical.abstract_suffix_ratio": self.lexical.abstract_suffix_ratio,
            "lexical.concreteness_proxy": self.lexical.concreteness_proxy,
            "lexical.terminology_concentration": self.lexical.terminology_concentration,
            "lexical.local_repetition_rate": self.lexical.local_lemma_repetition_rate,
            "syntax.median_sentence_length": self.syntax.median_sentence_length,
            "syntax.sentence_length_iqr": self.syntax.sentence_length_iqr,
            "syntax.mean_dependency_distance": self.syntax.mean_dependency_distance,
            "syntax.mean_parse_tree_depth": self.syntax.mean_parse_tree_depth,
            "syntax.subordination_ratio": self.syntax.subordination_ratio,
            "syntax.coordination_ratio": self.syntax.coordination_ratio,
            "syntax.clauses_per_sentence": self.syntax.clauses_per_sentence,
            "syntax.embedded_heavy_ratio": self.syntax.embedded_heavy_sentence_ratio,
            "syntax.mean_np_length": self.syntax.mean_noun_phrase_length,
            "syntax.complex_np_ratio": self.syntax.complex_noun_phrase_ratio,
            "syntax.passive_voice_ratio": self.syntax.passive_voice_ratio,
            "syntax.fragment_ratio": self.syntax.fragment_ratio,
            "cohesion.adjacent_overlap": self.cohesion.adjacent_lemma_overlap,
            "cohesion.global_cohesion": self.cohesion.global_lexical_cohesion,
            "cohesion.entity_continuity": self.cohesion.entity_continuity_ratio,
            "cohesion.paragraph_overlap": self.cohesion.paragraph_boundary_overlap,
            "cohesion.connective_density": self.cohesion.connective_density_per_100_words,
            "cohesion.ambiguous_pronoun_rate": self.cohesion.ambiguous_pronoun_rate_per_100_sents,
            "discourse.mean_paragraph_words": self.discourse.mean_paragraph_words,
            "discourse.explicit_transition_ratio": self.discourse.explicit_paragraph_transition_ratio,
            "discourse.hedging_rate": self.discourse.hedging_epistemic_rate,
            "discourse.evidence_marker_rate": self.discourse.evidence_citation_marker_rate,
            "discourse.thematic_continuity": self.discourse.thematic_progression_continuity,
            "rhythm.sentence_length_cv": self.rhythm.sentence_length_cv,
            "rhythm.sentence_length_autocorr": self.rhythm.sentence_length_autocorrelation,
            "rhythm.short_sentence_ratio": self.rhythm.short_sentence_ratio,
            "rhythm.long_sentence_ratio": self.rhythm.long_sentence_ratio,
            "rhythm.words_between_punct": self.rhythm.mean_words_between_punctuation,
            "rhythm.parallelism_ratio": self.rhythm.parallelism_ratio,
            "foregrounding.unusual_collocation_rate": self.foregrounding.unusual_collocation_rate,
            "foregrounding.initial_conjunction_ratio": self.foregrounding.sentence_initial_conjunction_ratio,
            "foregrounding.density": self.foregrounding.foregrounding_density,
            "narrative.dialogue_char_ratio": self.narrative.dialogue_char_ratio,
            "narrative.past_tense_ratio": self.narrative.past_tense_ratio,
            "narrative.first_person_ratio": self.narrative.first_person_ratio,
            "narrative.action_verb_ratio": self.narrative.action_verb_ratio,
            "narrative.modifier_to_verb_ratio": self.narrative.modifier_to_verb_ratio,
            "register.informational_vs_involved": self.register_profile.informational_vs_involved,
            "register.narrative_vs_expository": self.register_profile.narrative_vs_expository,
            "register.explicit_vs_situated": self.register_profile.explicit_vs_situated,
            "register.abstract_vs_concrete": self.register_profile.abstract_vs_concrete,
            "register.nominalization_rate": self.register_profile.nominalization_per_100_words,
            "register.contraction_rate": self.register_profile.contraction_per_100_words,
            "voice.semicolon_per_1k": self.voice.semicolon_per_1k_words,
            "voice.emdash_per_1k": self.voice.emdash_per_1k_words,
            "voice.parenthetical_per_1k": self.voice.parenthetical_per_1k_words,
        }


class SentenceProfile(BaseModel):
    index: int
    paragraph_index: int
    start_char: int
    end_char: int
    word_count: int
    dependency_distance: float
    parse_depth: int
    clause_count: int
    is_fragment: bool
    is_dialogue: bool


class ParagraphProfile(BaseModel):
    index: int
    start_char: int
    end_char: int
    word_count: int
    sentence_count: int
    mean_sentence_length: float
    mean_dependency_distance: float
    dialogue_ratio: float
    fragment_count: int
    informational_density: float


class SectionAnalysis(BaseModel):
    index: int
    title: str
    text_function: str
    snapshot: DimensionSnapshot
    assigned_mode: str | None = None


class HierarchicalAnalysis(BaseModel):
    """Multi-level textual measurements: sentence -> paragraph -> section -> document."""

    document: DimensionSnapshot
    sections: list[SectionAnalysis] = Field(default_factory=list)
    paragraphs: list[ParagraphProfile] = Field(default_factory=list)
    sentences: list[SentenceProfile] = Field(default_factory=list)
    dialogue_snapshot: DimensionSnapshot | None = None
    narration_snapshot: DimensionSnapshot | None = None
