"""Linguistic lexicons and static resources for interpretable feature extraction.

All lexicons are deterministic and transparent—no generative models involved.
"""

from __future__ import annotations

# Most frequent English function words for topic-resistant stylometry (Burrows' Delta)
FUNCTION_WORDS: tuple[str, ...] = (
    "the", "of", "and", "to", "a", "in", "that", "is", "was", "he", "for", "it",
    "with", "as", "his", "on", "be", "at", "by", "i", "this", "had", "not", "are",
    "but", "from", "or", "have", "an", "they", "which", "one", "you", "were", "her",
    "all", "she", "there", "would", "their", "we", "him", "been", "has", "when",
    "who", "will", "more", "no", "if", "out", "so", "up", "into", "about", "than",
    "them", "can", "only", "other", "could", "its", "then", "now", "also", "after",
    "over", "such", "our", "even", "most", "any", "these", "through", "before",
    "where", "while", "because", "though", "although", "yet", "nor", "until",
    "unless", "since", "whether", "however", "therefore", "thus", "still", "already",
    "never", "always", "perhaps", "maybe", "rather", "quite", "just", "very",
    "too", "almost", "enough", "against", "between", "under", "without", "within",
    "across", "toward", "towards", "upon", "around", "along", "behind", "beside",
    "beyond", "during", "among", "throughout",
)

FUNCTION_WORD_SET: frozenset[str] = frozenset(FUNCTION_WORDS)

# Common high-frequency content lemmas (used with word length + spaCy OOV/lexeme cues
# to estimate lexical frequency/rarity without external downloads).
COMMON_CONTENT_LEMMAS: frozenset[str] = frozenset({
    "say", "get", "make", "go", "know", "take", "see", "come", "think", "look",
    "want", "give", "use", "find", "tell", "ask", "work", "seem", "feel", "try",
    "leave", "call", "good", "new", "first", "last", "long", "great", "little",
    "own", "old", "right", "big", "high", "different", "small", "large", "next",
    "early", "young", "important", "few", "public", "bad", "same", "able", "time",
    "year", "people", "way", "day", "man", "thing", "woman", "life", "child",
    "world", "school", "state", "family", "student", "group", "country", "problem",
    "hand", "part", "place", "case", "week", "company", "system", "program",
    "question", "number", "night", "point", "home", "water", "room", "mother",
    "area", "money", "story", "fact", "month", "lot", "study", "book", "eye",
    "job", "word", "business", "issue", "side", "kind", "head", "house", "service",
    "friend", "father", "power", "hour", "game", "line", "end", "member", "law",
    "car", "city", "community", "name", "president", "team", "minute", "idea",
    "kid", "body", "information", "back", "parent", "face", "others", "level",
    "office", "door", "health", "person", "art", "war", "history", "party",
    "result", "change", "morning", "reason", "research", "girl", "guy", "moment",
    "air", "teacher", "force", "education", "walk", "run", "stand", "sit", "turn",
    "move", "live", "believe", "hold", "bring", "happen", "write", "provide",
    "lose", "pay", "meet", "include", "continue", "set", "learn", "lead", "understand",
    "watch", "follow", "stop", "create", "speak", "read", "allow", "add", "spend",
    "grow", "open", "win", "offer", "remember", "love", "consider", "appear", "buy",
    "wait", "serve", "die", "send", "expect", "build", "stay", "fall", "cut",
    "reach", "kill", "remain", "suggest", "raise", "pass", "sell", "require",
    "report", "decide", "pull", "hear", "play", "keep", "begin", "help", "talk",
    "start", "show", "put", "mean", "let", "need", "become", "close", "dark",
    "light", "cold", "hot", "warm", "red", "black", "white", "blue", "green",
    "gold", "silver", "stone", "fire", "wind", "rain", "snow", "tree", "forest",
    "river", "sea", "mountain", "road", "wall", "gate", "sword", "king", "queen",
    "voice", "sound", "heart", "blood", "breath", "shadow", "step", "ground",
    "floor", "table", "chair", "window", "street", "sky", "sun", "moon", "star",
})

# Discourse connectives grouped by rhetorical relation
CONNECTIVES_CAUSAL: frozenset[str] = frozenset({
    "because", "therefore", "thus", "hence", "consequently", "accordingly",
    "since", "so", "as a result", "for this reason", "due to", "owing to",
    "thereby", "whereby",
})

CONNECTIVES_CONTRASTIVE: frozenset[str] = frozenset({
    "however", "but", "yet", "although", "though", "whereas", "nevertheless",
    "nonetheless", "conversely", "instead", "rather", "still", "despite",
    "in contrast", "on the other hand", "even though", "while", "alternatively",
})

CONNECTIVES_ADDITIVE: frozenset[str] = frozenset({
    "moreover", "furthermore", "additionally", "besides", "likewise", "similarly",
    "also", "in addition", "indeed", "notably", "especially", "for example",
    "for instance", "specifically", "namely", "that is",
})

CONNECTIVES_TEMPORAL: frozenset[str] = frozenset({
    "then", "meanwhile", "subsequently", "previously", "earlier", "later",
    "afterward", "afterwards", "finally", "eventually", "simultaneously",
    "before", "after", "until", "soon", "immediately", "thereafter", "first",
    "second", "third", "next", "initially",
})

ALL_CONNECTIVES: frozenset[str] = (
    CONNECTIVES_CAUSAL
    | CONNECTIVES_CONTRASTIVE
    | CONNECTIVES_ADDITIVE
    | CONNECTIVES_TEMPORAL
)

# Epistemic / hedging and scholarly evidence markers
HEDGING_MARKERS: frozenset[str] = frozenset({
    "perhaps", "possibly", "probably", "arguably", "apparently", "seemingly",
    "likely", "unlikely", "suggest", "indicate", "appear", "seem", "tend",
    "might", "may", "could", "plausibly", "presumably", "largely", "mostly",
    "partially", "somewhat", "relatively", "roughly", "approximately",
})

EVIDENCE_CITATION_MARKERS: frozenset[str] = frozenset({
    "evidence", "archive", "archival", "source", "sources", "chronicle", "treaty",
    "document", "record", "records", "correspondence", "manuscript", "ledger",
    "according", "demonstrate", "corroborate", "attest", "cite", "citation",
    "argues", "contends", "maintains", "historiography", "historiographical",
    "scholar", "scholars", "historian", "historians", "analysis", "data",
    "empirical", "testimony", "account", "accounts", "statute", "decree",
    "cf", "ibid", "et al", "see also",
})

# Abstract / nominalization morphological suffixes (Biber dimension 1 & 4)
NOMINALIZATION_SUFFIXES: tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ship",
    "hood", "acy", "ology", "ization", "isation",
)

# Concrete / sensory vocabulary cues (physical, perceptual, bodily, material)
CONCRETE_SENSORY_LEMMAS: frozenset[str] = frozenset({
    "stone", "wood", "iron", "steel", "glass", "ash", "dust", "mud", "clay",
    "sand", "water", "rain", "snow", "ice", "fire", "flame", "smoke", "steam",
    "wind", "breeze", "storm", "thunder", "lightning", "sun", "moon", "star",
    "shadow", "light", "dark", "blood", "bone", "skin", "hand", "finger", "palm",
    "fist", "arm", "shoulder", "chest", "heart", "breath", "throat", "mouth",
    "lip", "tooth", "tongue", "eye", "ear", "hair", "face", "jaw", "knee", "foot",
    "boot", "cloak", "coat", "blade", "sword", "knife", "bow", "arrow", "shield",
    "door", "gate", "wall", "window", "floor", "ceiling", "roof", "stair", "table",
    "chair", "bed", "lamp", "candle", "lantern", "torch", "bread", "wine", "salt",
    "copper", "brass", "silver", "gold", "leather", "silk", "wool", "linen",
    "tree", "branch", "leaf", "root", "bark", "moss", "grass", "thorn", "flower",
    "river", "creek", "lake", "sea", "wave", "shore", "hill", "cliff", "ridge",
    "mountain", "valley", "forest", "road", "path", "cobble", "bridge", "tower",
    "smell", "scent", "odor", "taste", "bitter", "sweet", "sour", "sharp", "rough",
    "smooth", "cold", "warm", "hot", "wet", "dry", "heavy", "bright", "dim",
    "loud", "quiet", "whisper", "crack", "snap", "hum", "roar", "clatter", "thud",
    "red", "crimson", "scarlet", "blue", "green", "yellow", "black",
    "white", "gray", "grey", "brown", "pale", "amber", "violet",
})

# Biber private verbs (mental/emotional states -> involved register)
PRIVATE_VERBS: frozenset[str] = frozenset({
    "think", "know", "feel", "believe", "realize", "remember", "forget", "wonder",
    "guess", "suppose", "hope", "fear", "wish", "doubt", "imagine", "understand",
    "notice", "sense", "assume", "expect", "decide", "prefer", "love", "hate",
})

# Biber public verbs (speech/reporting -> narrative register)
PUBLIC_VERBS: frozenset[str] = frozenset({
    "say", "said", "tell", "told", "ask", "reply", "replied", "answer", "whisper",
    "shout", "yell", "bark", "call", "cry", "cried", "hiss", "growl", "murmur",
    "mutter", "declare", "announce", "claim", "explain", "warn", "promise",
    "admit", "deny", "insist", "argue", "report", "add", "snap", "snapped", "sigh",
})

STATIVE_COPULA_LEMMAS: frozenset[str] = frozenset({
    "be", "seem", "appear", "become", "remain", "stay", "exist", "belong",
    "contain", "consist", "resemble", "possess", "own", "have",
})

# Deictic / situated time & place adverbials (Biber Dimension 3 negative)
SITUATED_ADVERBIALS: frozenset[str] = frozenset({
    "here", "there", "now", "then", "today", "tonight", "yesterday", "tomorrow",
    "nearby", "outside", "inside", "upstairs", "downstairs", "abroad", "ahead",
    "behind", "below", "above", "soon", "lately", "recently",
})

# Pronouns for ambiguity resolution
SINGULAR_ANIM_PRONOUNS: frozenset[str] = frozenset({"he", "him", "his", "she", "her", "hers"})
PLURAL_PRONOUNS: frozenset[str] = frozenset({"they", "them", "their", "theirs"})
NEUTER_PRONOUNS: frozenset[str] = frozenset({"it", "its"})
THIRD_PERSON_PRONOUNS: frozenset[str] = (
    SINGULAR_ANIM_PRONOUNS | PLURAL_PRONOUNS | NEUTER_PRONOUNS
)
FIRST_PERSON_PRONOUNS: frozenset[str] = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"})
SECOND_PERSON_PRONOUNS: frozenset[str] = frozenset({"you", "your", "yours", "yourself", "yourselves"})
