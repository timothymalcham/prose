"""ProseEngine: main drop-in library facade for writing software projects."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from prose_engine.adjudication.templates import render_observations
from prose_engine.analyzers.runner import run_hierarchical_analysis
from prose_engine.baselines.goal_fit import evaluate_goal_fit
from prose_engine.baselines.reference import evaluate_reference_bands
from prose_engine.baselines.self_baseline import evaluate_self_baseline
from prose_engine.ml.anomaly import BaselineAnomalyDetector
from prose_engine.ml.clustering import StylisticModeDiscoverer
from prose_engine.ml.longitudinal import LongitudinalTracker
from prose_engine.ml.voice_model import DiscriminativeVoiceComparison, VoiceModel
from prose_engine.models.document import DocumentInput, DocumentMetadata, SectionInput
from prose_engine.models.evidence import FeatureTrajectoryLabel
from prose_engine.models.goals import GoalPresets, ProtectedFeature, WriterGoalProfile
from prose_engine.models.metrics import DimensionSnapshot
from prose_engine.models.profile import (
    DocumentRecord,
    FeedbackAction,
    WriterFeedbackRecord,
    WriterProfile,
)
from prose_engine.models.report import (
    AnalysisReport,
    BaselineComparison,
    WriterUnderstanding,
)
from prose_engine.storage.base import ProfileStore
from prose_engine.storage.memory import InMemoryStore


class ProseEngine:
    """Voice-preserving, strictly non-generative prose analysis & writer-learning engine.

    Designed to be dropped into writing editors, web apps, notebooks, or CLIs.
    Accepts any `ProfileStore` (e.g., `SQLiteStore`, `InMemoryStore`, or custom
    host-app persistence) and never generates or rewrites prose.
    """

    def __init__(
        self,
        store: ProfileStore | None = None,
        spacy_model: str = "en_core_web_sm",
        isolate_dialogue: bool = True,
    ) -> None:
        self.store: ProfileStore = store if store is not None else InMemoryStore()
        self.spacy_model = spacy_model
        self.isolate_dialogue = isolate_dialogue
        self._anomaly_detector = BaselineAnomalyDetector()
        self._mode_discoverer = StylisticModeDiscoverer()
        self._voice_model = VoiceModel()
        self._longitudinal = LongitudinalTracker()

    # ------------------------------------------------------------------
    # Writer profile & goal management
    # ------------------------------------------------------------------
    def create_writer(
        self,
        writer_id: str,
        goal_profile: WriterGoalProfile | str | None = None,
        *,
        store_raw_text: bool = False,
        overwrite: bool = False,
    ) -> WriterProfile:
        """Create and persist a new writer profile with declared writing goals.

        `goal_profile` may be a `WriterGoalProfile`, a plain-English description
        (parsed deterministically via `GoalPresets.from_natural_description`), or None.
        """
        existing = self.store.get_profile(writer_id)
        if existing is not None and not overwrite:
            raise ValueError(f"Writer '{writer_id}' already exists. Pass overwrite=True to replace.")

        if isinstance(goal_profile, str):
            resolved_goal = GoalPresets.from_natural_description(goal_profile)
        elif goal_profile is None:
            resolved_goal = WriterGoalProfile()
        else:
            resolved_goal = goal_profile

        profile = WriterProfile(
            writer_id=writer_id,
            goal_profile=resolved_goal,
            store_raw_text=store_raw_text,
        )
        self.store.save_profile(profile)
        return profile

    def get_profile(self, writer_id: str) -> WriterProfile | None:
        return self.store.get_profile(writer_id)

    def update_goals(
        self,
        writer_id: str,
        goal_profile: WriterGoalProfile | str,
    ) -> WriterProfile:
        """Update a writer's declared goals without erasing their learned baseline."""
        profile = self._require_profile(writer_id)
        resolved = (
            GoalPresets.from_natural_description(goal_profile)
            if isinstance(goal_profile, str)
            else goal_profile
        )
        profile.goal_profile = resolved
        profile.feedback_history.append(
            WriterFeedbackRecord(
                feedback_id=f"fb_{uuid.uuid4().hex[:10]}",
                pattern_key="goal.update",
                dimension="goal",
                action=FeedbackAction.CHANGE_GOAL,
                note=f"Updated goal to: {resolved.label} ({resolved.genre.value})",
            )
        )
        profile.updated_at = datetime.now(UTC)
        self.store.save_profile(profile)
        return profile

    def protect_feature(
        self,
        writer_id: str,
        feature_key: str,
        reason: str,
        scope: str = "global",
    ) -> WriterProfile:
        """Mark a stylistic pattern as protected so the engine never nudges to normalize it."""
        profile = self._require_profile(writer_id)
        if not any(
            pf.feature_key == feature_key and pf.scope == scope
            for pf in profile.protected_features
        ):
            profile.protected_features.append(
                ProtectedFeature(feature_key=feature_key, reason=reason, scope=scope)
            )
        profile.feedback_history.append(
            WriterFeedbackRecord(
                feedback_id=f"fb_{uuid.uuid4().hex[:10]}",
                pattern_key=feature_key,
                dimension=feature_key.split(".")[0],
                action=FeedbackAction.PROTECT_FEATURE,
                context_function=scope,
                note=reason,
            )
        )
        profile.updated_at = datetime.now(UTC)
        self.store.save_profile(profile)
        return profile

    def unprotect_feature(
        self,
        writer_id: str,
        feature_key: str,
        scope: str | None = None,
    ) -> WriterProfile:
        profile = self._require_profile(writer_id)
        profile.protected_features = [
            pf
            for pf in profile.protected_features
            if not (pf.feature_key == feature_key and (scope is None or pf.scope == scope))
        ]
        profile.updated_at = datetime.now(UTC)
        self.store.save_profile(profile)
        return profile

    def record_feedback(
        self,
        writer_id: str,
        pattern_key: str,
        action: FeedbackAction,
        *,
        dimension: str | None = None,
        document_id: str | None = None,
        observation_id: str | None = None,
        context_function: str = "general",
        note: str | None = None,
    ) -> WriterProfile:
        """Record writer feedback as preference & interpretation data.

        - `MARK_INTENTIONAL`: raises flagging threshold & lowers priority for that pattern.
        - `DISMISS`: slightly raises threshold & lowers priority.
        - `ACCEPT`: increases prioritization for future occurrences of that pattern.
        - `PROTECT_FEATURE`: protects the feature from normalization in `context_function`.
        """
        profile = self._require_profile(writer_id)
        dim = dimension or (pattern_key.split(".")[0] if "." in pattern_key else "general")

        if action == FeedbackAction.PROTECT_FEATURE:
            return self.protect_feature(
                writer_id=writer_id,
                feature_key=pattern_key,
                reason=note or "Protected via writer feedback.",
                scope=context_function,
            )

        record = WriterFeedbackRecord(
            feedback_id=f"fb_{uuid.uuid4().hex[:10]}",
            document_id=document_id,
            observation_id=observation_id,
            pattern_key=pattern_key,
            dimension=dim,
            action=action,
            context_function=context_function,
            note=note,
        )
        profile.feedback_history.append(record)

        # Update learned threshold and priority adjustments smoothly
        cur_thresh = profile.pattern_threshold_adjustments.get(pattern_key, 0.0)
        cur_prio = profile.pattern_priority_adjustments.get(pattern_key, 0.0)

        if action == FeedbackAction.MARK_INTENTIONAL:
            profile.pattern_threshold_adjustments[pattern_key] = round(min(2.0, cur_thresh + 0.35), 3)
            profile.pattern_priority_adjustments[pattern_key] = round(max(-0.45, cur_prio - 0.15), 3)
        elif action == FeedbackAction.DISMISS:
            profile.pattern_threshold_adjustments[pattern_key] = round(min(2.0, cur_thresh + 0.15), 3)
            profile.pattern_priority_adjustments[pattern_key] = round(max(-0.45, cur_prio - 0.08), 3)
        elif action == FeedbackAction.ACCEPT:
            profile.pattern_threshold_adjustments[pattern_key] = round(max(-0.4, cur_thresh - 0.1), 3)
            profile.pattern_priority_adjustments[pattern_key] = round(min(0.35, cur_prio + 0.12), 3)

        profile.updated_at = datetime.now(UTC)
        self.store.save_profile(profile)
        return profile

    # ------------------------------------------------------------------
    # Core analysis API
    # ------------------------------------------------------------------
    def analyze_stateless(
        self,
        text: str,
        goal_profile: WriterGoalProfile | str | None = None,
        *,
        metadata: DocumentMetadata | None = None,
        sections: list[SectionInput] | None = None,
    ) -> AnalysisReport:
        """Analyze prose without requiring or mutating a stored writer profile."""
        meta = metadata or DocumentMetadata()
        doc_id = meta.document_id or f"doc_{uuid.uuid4().hex[:10]}"
        meta = meta.model_copy(update={"document_id": doc_id})

        if isinstance(goal_profile, str):
            base_goal = GoalPresets.from_natural_description(goal_profile)
        elif goal_profile is None:
            base_goal = WriterGoalProfile()
        else:
            base_goal = goal_profile
        effective_goal = base_goal.with_override(meta.section_goal_override)

        _, hierarchy = run_hierarchical_analysis(
            text=text,
            goal=effective_goal,
            sections=sections,
            spacy_model=self.spacy_model,
            isolate_dialogue=self.isolate_dialogue,
        )

        baselines = BaselineComparison(
            self_deltas=[],
            goal_assessments=evaluate_goal_fit(hierarchy.document, effective_goal, meta.text_function),
            reference_positions=evaluate_reference_bands(hierarchy.document, effective_goal),
        )
        observations = render_observations(
            hierarchy=hierarchy,
            baselines=baselines,
            goal=effective_goal,
            metadata=meta,
            profile=None,
        )

        return AnalysisReport(
            document_id=doc_id,
            writer_id=None,
            metadata=meta,
            effective_goal=effective_goal,
            hierarchy=hierarchy,
            baselines=baselines,
            observations=observations,
        )

    def analyze(
        self,
        writer_id: str,
        text: str,
        *,
        metadata: DocumentMetadata | None = None,
        sections: list[SectionInput] | None = None,
        learn: bool = True,
    ) -> AnalysisReport:
        """Analyze prose for a tracked writer against all three baselines (self,
        goal, reference), run ML inference, adjudicate intentionality, and
        optionally update the writer's evolving profile.
        """
        profile = self._require_profile(writer_id)
        meta = metadata or DocumentMetadata()
        doc_id = meta.document_id or f"doc_{uuid.uuid4().hex[:10]}"
        meta = meta.model_copy(update={"document_id": doc_id})
        effective_goal = profile.goal_profile.with_override(meta.section_goal_override)

        _, hierarchy = run_hierarchical_analysis(
            text=text,
            goal=effective_goal,
            sections=sections,
            spacy_model=self.spacy_model,
            isolate_dialogue=self.isolate_dialogue,
        )
        snap = hierarchy.document
        fv = snap.to_feature_vector()

        # Compare against PRIOR history before appending the new document
        prior_history = [d for d in profile.documents if d.document_id != doc_id]

        self_deltas = evaluate_self_baseline(snap, prior_history, meta)
        goal_assessments = evaluate_goal_fit(snap, effective_goal, meta.text_function)
        ref_positions = evaluate_reference_bands(snap, effective_goal)

        anomaly = self._anomaly_detector.score_against_history(fv, prior_history)
        voice_dist = self._voice_model.distance_from_self(snap, prior_history)
        matched_mode = self._mode_discoverer.assign_mode(fv, profile.stylistic_modes, prior_history)

        # Also assign discovered modes to explicit sections if present
        for sec in hierarchy.sections:
            sec.assigned_mode = self._mode_discoverer.assign_mode(
                sec.snapshot.to_feature_vector(), profile.stylistic_modes, prior_history
            )

        baselines = BaselineComparison(
            self_deltas=self_deltas,
            goal_assessments=goal_assessments,
            reference_positions=ref_positions,
            anomaly_score=anomaly.score if anomaly else None,
            is_baseline_outlier=anomaly.is_outlier if anomaly else False,
            outlier_contributing_features=anomaly.contributing_features if anomaly else [],
            matched_stylistic_mode=matched_mode,
            voice_distance_from_self=voice_dist,
        )

        observations = render_observations(
            hierarchy=hierarchy,
            baselines=baselines,
            goal=effective_goal,
            metadata=meta,
            profile=profile,
        )

        # Update learned profile if learn=True
        if learn:
            doc_record = self._build_document_record(
                doc_id=doc_id,
                meta=meta,
                snap=snap,
                dialogue_snap=hierarchy.dialogue_snapshot,
                narration_snap=hierarchy.narration_snapshot,
                raw_text=text if profile.store_raw_text else None,
            )
            # Replace existing record if re-analyzing the same document_id
            profile.documents = [*prior_history, doc_record]
            self._recompute_learned_models(profile)
            profile.updated_at = datetime.now(UTC)
            self.store.save_profile(profile)

        # Surface notable longitudinal highlights (experiments, regressions, stable signatures)
        highlights = [
            ev
            for ev in profile.feature_evolutions.values()
            if ev.trajectory_label
            in {
                FeatureTrajectoryLabel.RECENT_EXPERIMENT,
                FeatureTrajectoryLabel.POSSIBLE_REGRESSION,
                FeatureTrajectoryLabel.CONTROLLED_RANGE,
            }
        ][:8]

        return AnalysisReport(
            document_id=doc_id,
            writer_id=writer_id,
            metadata=meta,
            effective_goal=effective_goal,
            hierarchy=hierarchy,
            baselines=baselines,
            observations=observations,
            longitudinal_highlights=highlights,
            voice_summary=profile.voice_signature,
        )

    def analyze_document(
        self,
        writer_id: str,
        document: DocumentInput,
        *,
        learn: bool = True,
    ) -> AnalysisReport:
        """Convenience wrapper accepting a `DocumentInput` model."""
        return self.analyze(
            writer_id=writer_id,
            text=document.text,
            metadata=document.metadata,
            sections=document.sections,
            learn=learn,
        )

    # ------------------------------------------------------------------
    # Synthesized writer understanding & voice comparisons
    # ------------------------------------------------------------------
    def get_writer_understanding(self, writer_id: str) -> WriterUnderstanding:
        """Return a structured summary of what the engine has learned about
        a writer's prose, range, trajectory, voice, and alignment with goals.
        """
        profile = self._require_profile(writer_id)
        if profile.documents and not profile.feature_evolutions:
            self._recompute_learned_models(profile)
            self.store.save_profile(profile)

        evos = list(profile.feature_evolutions.values())
        stable = [e for e in evos if e.trajectory_label == FeatureTrajectoryLabel.STABLE_SIGNATURE]
        controlled = [e for e in evos if e.trajectory_label == FeatureTrajectoryLabel.CONTROLLED_RANGE]
        experiments = [e for e in evos if e.trajectory_label == FeatureTrajectoryLabel.RECENT_EXPERIMENT]
        regressions = [e for e in evos if e.trajectory_label == FeatureTrajectoryLabel.POSSIBLE_REGRESSION]

        projects = sorted({d.metadata.project_id for d in profile.documents})
        total_words = sum(d.word_count for d in profile.documents)

        # Evaluate aggregate goal alignment using most recent snapshot if available
        goal_summary = []
        if profile.documents:
            ordered = sorted(profile.documents, key=lambda d: d.metadata.timestamp)
            latest = ordered[-1]
            if latest.snapshot_summary is not None:
                goal_summary = evaluate_goal_fit(
                    latest.snapshot_summary, profile.goal_profile, latest.metadata.text_function
                )

        narrative_summary = self._render_understanding_summary(
            profile=profile,
            total_words=total_words,
            stable=stable,
            controlled=controlled,
            experiments=experiments,
            regressions=regressions,
        )

        return WriterUnderstanding(
            writer_id=writer_id,
            goal_profile=profile.goal_profile,
            document_count=len(profile.documents),
            total_words_analyzed=total_words,
            projects=projects,
            stable_signatures=stable,
            controlled_ranges=controlled,
            recent_experiments=experiments,
            possible_regressions=regressions,
            stylistic_modes=profile.stylistic_modes,
            voice_signature=profile.voice_signature,
            protected_features=[
                {"feature_key": pf.feature_key, "scope": pf.scope, "reason": pf.reason}
                for pf in profile.all_protected_features()
            ],
            goal_alignment_summary=goal_summary,
            narrative_summary=narrative_summary,
        )

    def compare_voice_subsets(
        self,
        writer_id: str,
        *,
        filter_a,
        filter_b,
    ) -> DiscriminativeVoiceComparison | None:
        """Discriminatively compare two subsets of a writer's corpus (e.g., two
        projects, two POV characters, or early vs late drafts) using
        topic-resistant stylometry.
        """
        profile = self._require_profile(writer_id)
        group_a = [d for d in profile.documents if filter_a(d)]
        group_b = [d for d in profile.documents if filter_b(d)]
        return self._voice_model.compare_voice_groups(group_a, group_b)

    # ------------------------------------------------------------------
    # Privacy & data lifecycle controls
    # ------------------------------------------------------------------
    def delete_project(self, writer_id: str, project_id: str) -> int:
        """Erase all records for a project and recompute learned models cleanly."""
        removed = self.store.delete_project(writer_id, project_id)
        if removed:
            profile = self.store.get_profile(writer_id)
            if profile is not None:
                self._recompute_learned_models(profile)
                self.store.save_profile(profile)
        return removed

    def delete_writer(self, writer_id: str) -> bool:
        return self.store.delete_profile(writer_id)

    def export_writer_json(self, writer_id: str) -> str:
        return self.store.export_writer_json(writer_id)

    def import_writer_json(self, raw_json: str) -> WriterProfile:
        return self.store.import_writer_json(raw_json)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _require_profile(self, writer_id: str) -> WriterProfile:
        profile = self.store.get_profile(writer_id)
        if profile is None:
            raise KeyError(f"Writer '{writer_id}' not found. Call create_writer() first.")
        return profile

    def _build_document_record(
        self,
        doc_id: str,
        meta: DocumentMetadata,
        snap: DimensionSnapshot,
        dialogue_snap: DimensionSnapshot | None,
        narration_snap: DimensionSnapshot | None,
        raw_text: str | None,
    ) -> DocumentRecord:
        # Strip raw text excerpts from persisted summary if raw text storage is off
        persisted_snap = snap
        if raw_text is None:
            persisted_snap = snap.model_copy(deep=True)
            persisted_snap.surface.issues = []
            persisted_snap.lexical.repeated_lemma_spans = []
            persisted_snap.syntax.fragment_spans = []
            persisted_snap.syntax.heavy_embedding_spans = []
            persisted_snap.syntax.complex_np_spans = []
            persisted_snap.cohesion.ambiguous_pronouns = []
            persisted_snap.rhythm.parallel_spans = []
            persisted_snap.foregrounding.notable_spans = []

        return DocumentRecord(
            document_id=doc_id,
            metadata=meta,
            word_count=snap.surface.word_count,
            feature_vector=snap.to_feature_vector(),
            voice_function_words=snap.voice.function_word_profile,
            voice_pos_trigrams=snap.voice.pos_trigram_profile,
            voice_punctuation=snap.voice.punctuation_profile,
            recurring_motifs=snap.foregrounding.recurring_motifs,
            dialogue_feature_vector=dialogue_snap.to_feature_vector() if dialogue_snap else None,
            narration_feature_vector=narration_snap.to_feature_vector() if narration_snap else None,
            snapshot_summary=persisted_snap,
            raw_text=raw_text,
        )

    def _recompute_learned_models(self, profile: WriterProfile) -> None:
        protected_keys = {pf.feature_key for pf in profile.all_protected_features()}
        profile.feature_evolutions = self._longitudinal.analyze(
            profile.documents, protected_feature_keys=protected_keys
        )
        profile.stylistic_modes = self._mode_discoverer.discover(profile.documents)
        profile.voice_signature = self._voice_model.summarize_voice(profile.documents)

    def _render_understanding_summary(
        self,
        profile: WriterProfile,
        total_words: int,
        stable,
        controlled,
        experiments,
        regressions,
    ) -> str:
        """Deterministic template synthesis of what the engine has learned."""
        n = len(profile.documents)
        goal = profile.goal_profile
        parts = [
            f"Profile for '{profile.writer_id}' targeting {goal.label} "
            f"({goal.genre.value.replace('_', ' ')}, audience: {goal.audience_age.value.replace('_', ' ')}, "
            f"pace: {goal.pace.value}, dialect: {goal.dialect.value}).",
            f"Analyzed {n} text(s) totaling {total_words:,} words.",
        ]
        if n < 3:
            parts.append(
                "Longitudinal trajectories and stylistic mode clusters will mature once at least 3-4 texts are analyzed."
            )
        else:
            if stable:
                top_s = ", ".join(e.feature_key for e in stable[:4])
                parts.append(f"Stable signatures ({len(stable)}): {top_s}.")
            if controlled:
                top_c = ", ".join(e.feature_key for e in controlled[:3])
                parts.append(f"Controlled stylistic range ({len(controlled)}): {top_c}.")
            if experiments:
                top_e = ", ".join(e.feature_key for e in experiments[:3])
                parts.append(f"Recent stylistic experiments ({len(experiments)}): {top_e}.")
            if regressions:
                top_r = ", ".join(e.feature_key for e in regressions[:3])
                parts.append(f"Possible regressions to check ({len(regressions)}): {top_r}.")
            if profile.stylistic_modes:
                modes_str = "; ".join(
                    f"{m.label} ({len(m.document_ids)} texts)" for m in profile.stylistic_modes
                )
                parts.append(f"Discovered recurring stylistic modes: {modes_str}.")
            if profile.voice_signature.cross_topic_stability is not None:
                parts.append(
                    f"Topic-resistant voice stability: {profile.voice_signature.cross_topic_stability:.2f}."
                )
        if profile.all_protected_features():
            pf_str = ", ".join(pf.feature_key for pf in profile.all_protected_features())
            parts.append(f"Protected voice features: {pf_str}.")
        return " ".join(parts)
