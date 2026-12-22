# Designing a Voice-Preserving, Non-Generative Prose Analyzer

## The central problem: prose quality is multidimensional, conditional, and only partly objective

The most defensible foundation for a prose analyzer is to reject the idea that prose has a single latent quantity called “quality.” Human judgments of writing are affected by mechanics, rhetoric, content, genre expectations, reader characteristics, and the criteria raters are instructed to apply. Even expert evaluators can disagree substantially about what constitutes a problem in a text, and different kinds of defects dominate judgment at different quality levels. In one experimental study, mechanical errors influenced holistic judgments more strongly than content manipulations; other work has found that raters attend disproportionately to grammar and mechanics in weaker texts but shift toward rhetoric and holistic impressions in stronger ones. Expert predictions of reader problems also show surprisingly little overlap with actual reader responses. citeturn329175search8turn329175search9turn329175search10

This means that “objective versus subjective” should not be implemented as a binary. A better distinction is **degree and source of evidential constraint**. Some phenomena have relatively strong external criteria: a character's name changes accidentally, a pronoun has no plausible antecedent, punctuation creates an unintended parse, or a sentence contradicts information established two paragraphs earlier. Other phenomena are probabilistic: a particular syntactic configuration may increase processing difficulty for a particular audience, but that difficulty may be deliberate. Still others—ornateness, sparseness, repetition, fragmentation, unusual metaphor, archaism, sentence music—are inseparable from aesthetic intention and reader preference. Linguistic acceptability itself is not identical to grammaticality: judgments vary with context, processing difficulty, dialect, frequency, working memory and speaker background. citeturn388520search7turn388520search8turn388520search5

Literary stylistics makes the same point from another direction. Deviations from ordinary linguistic expectations—often discussed as **foregrounding**—can slow readers down while simultaneously increasing strikingness, affect or aesthetic attention. Eye-tracking work has confirmed slower reading and more regressions around foregrounded passages, but also large individual differences: some readers scarcely slow at all. Experiments with poetic similes have even found different preferences between expert and novice readers, with novices' preferences changing after they were prompted to interpret the figure. A feature that looks statistically “difficult,” therefore, may be doing exactly what the writer intends. citeturn104394search9turn104394search2turn104394search5

Genre expectations further alter how stylistic devices are processed. Experimental foregrounding research has found that readers' expectations about whether a passage is “literary” or journalistic can change their responses to rhetorical figures, although not all such effects replicate cleanly. More generally, corpus-linguistic work on register shows that linguistic features occur in systematic bundles associated with communicative situations and purposes rather than forming a universal ladder from “bad” to “good.” Academic exposition, conversation, fiction and journalism legitimately inhabit different regions of linguistic space. citeturn104394search4turn723559search0turn723559search3

The engine should consequently use an **evidence hierarchy rather than a quality hierarchy**:

| Evidence class | Typical phenomena | What the engine may legitimately say | What it should not say |
|---|---|---|---|
| **High-constraint** | probable typo, malformed punctuation, duplicate word, internal naming inconsistency, clear agreement error under the writer's selected dialect/register | “This is very likely unintended; here is the evidence.” | “Your prose is poor.” |
| **Strong empirical tendency** | ambiguous reference, excessive local embedding, cohesion breakdown, information overload for a specified audience | “This pattern is associated with greater processing demands here.” | “Complex sentences are bad.” |
| **Goal-conditioned convention** | sentence density, terminology load, explicit signposting, dialogue formality, exposition rate | “Relative to the audience and register you selected, this is unusually high/low.” | “You should write like the corpus average.” |
| **Voice-bearing / aesthetic** | fragments, unusual metaphor, repetition, rhythm, lexical rarity, archaic diction, parataxis, syntactic eccentricity | “This is distinctive in your corpus; here is where and what effect it may create.” | “Normalize this.” |
| **Weak or contested inference** | beauty, elegance, originality, emotional power, literary merit | “Readers may differ; confidence is low.” | automatic correction or authoritative judgment |

That taxonomy is an inference from the combined evidence: reader responses vary, acceptability is gradient, foregrounding can increase aesthetic effect, and register determines what linguistic configurations are appropriate. citeturn104394search0turn388520search8turn104394search6turn723559search4

## What the engine should actually measure

A useful analyzer should operate on **separate prose dimensions**, preserving the underlying measurements and examples rather than collapsing them into a score. Research tools such as Coh-Metrix and related systems already demonstrate that hundreds of interpretable lexical, syntactic and cohesion indices can be extracted from text; importantly, the research also shows why simplistic readability formulas are inadequate. Traditional formulas heavily reduce text difficulty to word and sentence length, yet word length is a poor proxy for actual lexical difficulty, and sentence length is not equivalent to syntactic complexity. Cohesion, semantics, prior knowledge and reader characteristics matter substantially. citeturn329175search6turn931513search0turn931513search2turn931513search4

A practical taxonomy for the engine would look like this:

| Dimension | Interpretable signals | What can reasonably be inferred | Evidence status |
|---|---|---|---|
| **Surface correctness** | spelling, punctuation patterns, agreement, malformed constructions, repeated/missing tokens | probable unintended errors, with dialect/register controls | comparatively strong |
| **Lexical profile** | frequency, concreteness, type/token measures, lexical diversity, repeated lemmas, function words, terminology concentration | vocabulary texture, repetition habits, accessibility relative to target readers | strong descriptively; quality implication contextual |
| **Syntax** | clause depth, dependency distance, subordination, coordination, phrase complexity, sentence-length distribution, fragments | characteristic sentence architecture and possible processing load | strong descriptively; aesthetic value contextual |
| **Reference & cohesion** | entity continuity, pronoun antecedence, lexical overlap, connectives, semantic recurrence, paragraph linkage | likely local continuity or discontinuity | moderate–strong, genre dependent |
| **Discourse organization** | paragraph transitions, rhetorical relations, topic progression, claim/evidence relationships | structural flow and explicitness | moderate; task dependent |
| **Rhythm & cadence** | sentence-length sequences, punctuation intervals, stress/syllabic proxies, repeated structures, parallelism | rhythmic habits and contrast points | descriptively useful; aesthetic effect weakly measurable |
| **Figurative / foregrounded language** | unusual collocations, semantic distance, rhetorical patterning, repetition, marked syntax | departure from the writer's or register's baseline | measurable deviation; value highly subjective |
| **Narrative delivery** | dialogue/narration proportions, tense/aspect distribution, pronoun/person patterns, description/action balance | stable narrative habits and shifts | descriptive, not inherently evaluative |
| **Register** | feature bundles associated with informational density, involvement, explicitness, nominal versus verbal expression | fit to communicative situation | well supported at aggregate level |
| **Idiolect / voice** | function words, POS sequences, character patterns, punctuation, syntactic motifs, preferred constructions | stable or evolving writer-specific tendencies | strongly supported for discrimination; interpretation requires care |

Register analysis is especially important because individual features rarely carry a single meaning in isolation. Biber's multidimensional tradition treats registers as configurations of co-occurring linguistic features tied to situational and communicative function rather than isolated variables. That is a much more appropriate model for distinguishing, say, a scholarly historical monograph from YA fantasy than asking which one has “better” sentence complexity. citeturn723559search0turn723559search1turn723559search8

Cohesion should likewise be contextual rather than maximized. Research on argumentative essays has found, for example, that lexical cohesion between claims can matter differently from cohesion within evidence, where some semantic diversity is expected. Earlier work using automatic cohesion measures has also found that global rather than purely local cohesion features can better correspond to expert quality judgments in some settings. In other words, “more lexical overlap” is not a universal objective. citeturn329175search2turn329175search6

Readability should be treated as a collection of reader-text relations rather than a grade level. A large modern readability corpus found that more theoretically grounded NLP features spanning syntactic complexity, lexical sophistication, cohesion and semantic characteristics can predict judgments better than classic formulas, while recent work has grouped such features into interpretable constructs such as informational density, noun-phrase complexity, lexical ease, narrativity and lexical variety. Lexical difficulty itself varies across reader populations and proficiency levels. citeturn931513search4turn931513search8turn931513search6

The engine should be particularly cautious about equating **frequency with correctness or quality**. A rare construction may be grammatical; a common construction may be stylistically inappropriate; and low-frequency dialect forms can be legitimate. Studies comparing production and acceptability show that frequency and judgments do not always line up, while dialect research demonstrates systematic grammatical variation that a standardized-English model could easily mislabel. citeturn388520search4turn388520search1turn388520search2

## Goals, audience and genre must condition every interpretation

Before interpreting measurements, the system needs a **writer intent profile**. This should not merely ask for “genre.” The relevant variables include intended readership, reading expertise, age range, purpose, narrative distance, desired pace, level of linguistic conspicuousness, degree of exposition, tolerance for ambiguity, historical or contemporary register, and whether the writer wants the prose to disappear behind the story or call attention to itself. Register research explicitly connects patterns of linguistic co-occurrence to situation and communicative purpose, supporting this kind of conditioning. citeturn723559search0turn723559search9

Those goals should be treated as **constraints and preferences, not labels that determine a target style**. “YA fantasy” should not become a statistical centroid that every YA fantasy writer is nudged toward. Reference corpora are useful for estimating ranges and detecting conspicuous differences, but not for deciding whether those differences are defects. Stylometry research demonstrates why: models can inadvertently learn topic and genre instead of individual style. Common nouns and proper nouns can strongly encode topic; cross-topic authorship experiments show that topic confusion remains a serious confound, while syntactic and POS-based representations are often more robust. citeturn140586search3turn140586search1turn140586search6

The comparison strategy should therefore have at least three baselines operating simultaneously: **the writer against themself**, **the current text against its declared communicative goal**, and **the text against a carefully matched reference distribution**. The first detects voice and evolution; the second identifies functional mismatches; the third provides context such as “unusual for contemporary middle-grade fantasy.” None of these comparisons means “worse.” This is a design inference supported by findings that register, topic, writing mode and time all materially affect stylometric measurements. citeturn493266search3turn493266search8turn140586search5

A writer's goals can also change within a single work. A battle scene may intentionally move toward shorter clauses and reduced description; a reflective chapter may increase syntactic embedding and lexical abstraction; dialogue belonging to one character may use a dialect deliberately rejected in the narration. The appropriate unit of analysis is consequently hierarchical: sentence → passage → scene/section → chapter → manuscript → writer corpus. Comparing only manuscript-wide averages would erase precisely the modulation that skillful prose often depends on. Research on discourse parsing and cohesion likewise points to the importance of relationships across multiple textual levels rather than isolated sentence statistics. citeturn329175search4turn329175search2

Consider how the same observation should be rendered under different goals:

| Observed pattern | Academic historical monograph | Fast-paced YA fantasy | Voice-preserving literary fantasy |
|---|---|---|---|
| Long noun phrases and nominalizations | “This passage is highly informationally dense. That is consistent with academic registers, but three adjacent phrases contain five embedded modifiers; readers may have difficulty tracking attachment.” | “This passage shifts sharply away from your normally verbal, action-oriented syntax and may slow the scene.” | “This density is unusual for you and occurs at the moment the narrator becomes reflective; the deviation may be serving emphasis.” |
| Short fragments | “Seven fragments occur in a section otherwise using formal expository syntax; verify that they are deliberate.” | “Fragments rise during the chase sequence and coincide with your shortest sentence-length band; this supports a faster cadence.” | “Fragmentation is one of your recurring high-distinctiveness patterns. It clusters around moments of shock and should not be normalized automatically.” |
| Repetition | “The same framing phrase appears six times across four pages and does not correspond to section structure; possible accidental redundancy.” | “Repeated lexical material may be making exposition feel static relative to your selected pace goal.” | “This repeated image recurs at emotionally salient moments throughout the manuscript; it behaves more like a motif than redundancy.” |

None of those observations requires generative AI. The language can come from **deterministic, author-written feedback templates whose variables are filled by measured features**, with optional prewritten pedagogical explanations for each pattern. The system need never compose prose, rewrite sentences or imitate an author.

## A high-level non-generative architecture

The most suitable architecture is not “train a model to recognize good writing.” It is a **layered measurement and inference system** in which relatively transparent components perform narrowly defined tasks and uncertainty survives all the way to the interface. This recommendation follows from the difficulty of disentangling topic, genre and authorship, the variation in human judgments, and evidence that even sophisticated authorship representations may encode latent variables other than pure “style.” citeturn493266search4turn140586search1turn140586search3

```text
Writer goals / audience / register / dialect / desired effects
                           │
                           ▼
                  Context & intent profile
                           │
Text ──► tokenization / POS / parsing / coreference / discourse analysis
                           │
                           ▼
                 Interpretable feature layer
 lexical │ syntax │ cohesion │ rhythm │ discourse │ mechanics │ style
                           │
                ┌──────────┼──────────┐
                ▼          ▼          ▼
          self-baseline  goal-fit   reference distributions
                │          │          │
                └──────────┼──────────┘
                           ▼
             discriminative / statistical inference
        anomaly detection │ clustering │ regression │ change detection
                           │
                           ▼
                  evidence adjudication
           confidence │ context │ intentionality │ abstention
                           │
                           ▼
                 template-based feedback
        examples + distributions + trends + tradeoffs
                           │
                           ▼
                     writer controls
     accept │ dismiss │ "intentional" │ annotate │ change goal
                           │
                           └────► updates future interpretation
```

The feature layer can use ordinary NLP infrastructure: tokenizers, morphological analyzers, POS taggers, constituency or dependency parsers, coreference systems, lexical resources, corpus frequencies and discourse parsers. Stylometric research supports interpretable features such as function-word profiles, character patterns, POS patterns and syntax, although each has different sensitivity to topic and genre. Function words have a long history in authorship analysis because they are frequent and comparatively less topic-dependent, but even they vary with register, so no feature should be treated as a pure fingerprint. citeturn329175search1turn140586search0turn140586search9

For learning, the system can remain entirely **non-generative**: regularized logistic or ordinal regression for narrowly defined classifications, linear or generalized additive models for interpretable associations, support-vector machines for discriminative style comparisons, clustering for discovering recurring patterns, isolation or one-class methods for detecting deviations from the writer's baseline, and time-series/change-detection methods for tracking evolution. The literature already shows strong stylometric performance from comparatively simple representations and discriminative models; in topic-confusion experiments, simple n-gram and POS-oriented approaches have sometimes outperformed pretrained transformer representations. citeturn140586search1turn493266search6

“Non-generative AI” should be defined carefully. Some classical statistical models are mathematically called *generative models* because they model probability distributions; that is unrelated to the contemporary product category “generative AI.” To honor the product requirement strictly, however, the production engine does not need either kind. It can use discriminative models plus descriptive and unsupervised statistical methods, with no text-generation model, no generative transformer, no sentence rewriting and no LLM-generated critique.

A crucial additional layer is **intentionality adjudication**. The machine cannot directly know whether a fragment, repetition or syntactic oddity was intended. It can only assemble evidence. A useful decision rule would combine: probability of mechanical error; recurrence elsewhere in the writer's corpus; concentration in rhetorically meaningful locations; conformity with selected dialect; consistency across character voices; deviation from the writer's baseline; and the writer's previous responses to similar flags. If evidence is conflicting, the correct output is “uncertain” rather than a correction. That is a design inference supported by the empirical instability of acceptability and by findings that stylistic deviations can themselves drive reader engagement. citeturn388520search5turn104394search6

## Learning the writer over time without normalizing them

Longitudinal modeling is one of the strongest reasons to build this system around **personal baselines rather than universal norms**. Stylometric studies explicitly challenge the assumption that an author's style is fixed. Diachronic corpora show measurable feature changes within writers, and change-point methods have identified both gradual drift and abrupt shifts in individual literary careers. More recent controlled work likewise reports that temporal distance can reduce authorship-verification confidence. citeturn493266search0turn493266search1turn493266search6

Accordingly, the writer profile should not be a permanent fingerprint. Each feature should have a distribution over time and, where possible, by project, genre, narrator, POV character and text function. The interface might show that median sentence length has barely changed in three years while variance has increased; parenthetical syntax has declined; sentence-initial conjunctions remain a stable signature; lexical abstraction rises only in essays; and intentional fragments have become more concentrated around emotionally intense passages. These are developmental observations, not scores. The rationale is strengthened by evidence that writing modality itself can alter sentence length, readability and POS distributions, making context metadata necessary for valid longitudinal comparison. citeturn493266search3

The system should explicitly distinguish **stable signature**, **controlled range**, **recent experiment**, and **possible regression/error pattern**. A stable signature is a feature that recurs across topics and projects; a controlled range is something the author modulates systematically; a recent experiment is a statistically meaningful departure whose success should be left to the writer and readers; a possible regression is a pattern associated with documented comprehension or correctness problems that has increased without evidence of intentionality. Those labels are conceptual design proposals grounded in stylometry's demonstrated sensitivity to topic, genre and time. citeturn140586search2turn493266search8

Writer feedback should itself become training data, but only as **preference and interpretation data**, not as a reward signal that silently remakes the author's prose. If a writer marks “sentence fragment: intentional” repeatedly in interior monologue, future occurrences in the same context should receive a higher threshold before being flagged. If they accept repeated warnings about ambiguous pronouns, the engine can prioritize those observations. The writer should be able to designate protected features—“my dialogue uses regional syntax,” “I intentionally use polysyndeton,” “do not optimize vocabulary simplicity”—so the model learns what *not* to normalize.

Pedagogically, this approach is more promising than simply issuing more corrections. Meta-analyses find that feedback can improve writing, including computer-mediated feedback, but effects are heterogeneous and depend on what feedback targets and who receives it. A 2024 meta-analysis found that surface feedback tends to improve surface outcomes, while deeper feedback is more effective for deeper outcomes; a broader automated-feedback meta-analysis reported a medium average effect but substantial heterogeneity across interventions. citeturn570491search1turn570491search5

The practical implication is that feedback should be **specific, evidenced and actionable rather than exhaustive**. A useful card might say:

> In this chapter, 11 of 18 sentences longer than 35 words contain at least two embedded relative or participial clauses. This pattern is uncommon in your action chapters but common in your reflective chapters. Three sentences also contain pronouns whose nearest grammatical antecedent is not the intended character. The first pattern may be a pacing choice; the antecedent issue is more likely to create unintended ambiguity.

That is much more useful than “clarity: 72/100,” because it separates observation, interpretation, evidence and uncertainty.

## Validation, bias, privacy, and the limits the product should admit

A prose analyzer should be validated **dimension by dimension**, not against one overall human score. Grammar-error flags should be evaluated for precision and recall against appropriately dialect-matched annotations. Cohesion findings should be compared with targeted expert judgments and reader comprehension data. Processing-load measures can be tested against reading times or comprehension. Voice features should be validated for stability across topic and genre. Goal-conditioned feedback should be assessed for whether writers and relevant target readers find the diagnosis accurate and useful. The research on automated essay scoring provides a cautionary lesson: collapsing disagreement into a single “gold” label can hide meaningful differences among human raters. citeturn509384search10turn509384search11

Validation should also include **adversarial confound tests**. Swap topics between writers and see whether the “voice” model still recognizes them; compare genres written by the same person; test early versus late work; isolate dialogue from narration; and test texts produced in different writing modes. Authorship research shows that topic, genre and writing mode can all masquerade as authorial style if the evaluation setup is not carefully controlled. citeturn140586search1turn140586search6turn493266search3

Bias testing is not optional. Automated essay systems have shown subgroup disparities, and even where an automated tool does not introduce unique bias it can reproduce bias already present in human judgments or labels. A 2024 study of automated essay scoring found small magnifications of demographic score differences in some groups; other work on elementary English learners found no unique predictive bias in the particular system studied but noted that automated and human scoring could reproduce the same underlying disparities. The lesson is not that automated analysis is necessarily biased, but that “agreement with humans” is insufficient evidence of fairness. citeturn509384search0turn509384search8

Dialect is especially sensitive. A prose engine trained primarily on standardized edited English could systematically reinterpret legitimate community grammar as error. Linguistic evidence shows genuine regional and social variation in syntax and demonstrates that acceptability can be shaped by identity, stigma and local norms. The engine therefore needs an explicit dialect policy: distinguish standard-register conventions from grammaticality, let writers select or describe their variety, and abstain when the system lacks adequate evidence for that variety. citeturn388520search1turn388520search2

Privacy requirements should be unusually strict because a longitudinal prose corpus may contain unpublished manuscripts, personal diaries, identifiable characters based on real people, research material and commercially valuable intellectual property. Current NIST guidance specifically notes privacy risks in machine-learning systems including unwanted attribute inference, reconstruction, de-anonymization and membership inference, and recommends managing privacy throughout the system lifecycle. UK GDPR guidance emphasizes purpose limitation and data minimization, while providing qualified rights to erasure and, in applicable cases, data portability. citeturn823122search6turn823122search7turn823122search1turn823122search2turn823122search3turn823122search4

The product design implication is a privacy-preserving default: raw manuscripts should be retained only when necessary and with explicit user control; extracted stylistic profiles should not be silently repurposed for unrelated model training; users should be able to delete projects and export their data; and cross-user learning should be opt-in and designed so that one writer's prose cannot be reconstructed or exposed to another. These recommendations follow directly from purpose-limitation, minimization and ML privacy-risk principles. citeturn823122search0turn823122search5

The engine should also make its **measurement boundaries** explicit. It can measure syntactic recurrence, lexical distributions, cohesion signals, deviations from baseline and correlations with reader behavior. It cannot reliably determine whether a metaphor is beautiful, whether a narrator is emotionally profound, whether a passage will become culturally important, whether an unconventional style is “genius,” or whether a reader *should* enjoy it. Empirical stylistics can study reader responses, but those responses are variable and context dependent rather than universal judgments. citeturn104394search0turn104394search3

The most important open research questions therefore concern the boundary between **measurable deviation and meaningful artistry**. We still lack strong general-purpose methods for separating stylistic signals from topic and genre; individual reader effects remain substantial; reliable computational measurements of rhythm and rhetorical effect are less mature than lexical and syntactic measurements; longitudinal style research is comparatively sparse; and automatically inferred “intentionality” cannot currently substitute for the writer's own judgment. citeturn493266search4turn493266search0turn104394search2

The strongest conception of this product is thus not an automated critic. It is an **instrument panel for prose**: a system that measures, contextualizes, remembers and compares; that knows when an observation is a probable error versus a stylistic tradeoff; that treats conventions as goals rather than laws; that learns the writer's evolving baseline instead of pulling them toward an average; and that preserves uncertainty whenever the evidence crosses from mechanics into aesthetics. The research supports automated, granular diagnosis and longitudinal pattern discovery far more strongly than it supports universal judgments of literary quality. citeturn570491search5turn140586search0turn493266search1turn104394search0