"""A4 v5 phrase set: lexicon/v5/echosense_bullying_phrases_v5.json.

1,333 draft sentences (ceb/tl/en/mixed) as Grade 6 kids say them, 22 regex
patterns, 63 safe sentences and ASR spelling variants. Every phrase keeps its
``category``, ``lang`` and ``source`` ("draft" = needs teacher review).

Severity (JSON 1-5 -> ours):
  1 mocking/exclusion   LOW
  2 insult              MEDIUM
  3 slur/vulgar/family  MEDIUM; lgbt_slur and vulgar family insults HIGH
  4 threat/extortion    HIGH
  5 self-harm           HIGH + action_needed:self_harm

Trigger rules (applied in detection/severity.py, held in detection/fusion.py):
  always            alerts on first hearing
  directed          needs an aimed marker (ka/ikaw/nimo/siya/you...)
  directed_hostile  aimed + (angry tone OR laughter OR same phrase 2+ in
                    10 min) at the mapped level; aimed only = LOW needs_review
  repeated          same phrase 3+ in 10 min
  expression_only   never alerts alone (context only)

Phrases already in the existing lexicon/blacklist keep their existing rules
(model/blacklist.py calls ``register_legacy``). Patterns are compiled and
vetted at load: one that matches a safe or everyday sentence is rejected.

Pure data: imports nothing from detection.severity or model.blacklist.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from detection.lexicon import LEXICON


# detection.transcript_quality imports detection.severity, which imports this
# module: import it lazily.
def normalize_transcript(value):
    from detection.transcript_quality import normalize_transcript as normalize

    return normalize(value)


def transcript_token_segments(value):
    from detection.transcript_quality import transcript_token_segments as segments

    return segments(value)

V5_PATH = Path(__file__).resolve().parents[1] / "lexicon" / "v5" / "echosense_bullying_phrases_v5.json"

ALWAYS = "always"
DIRECTED = "directed"
DIRECTED_HOSTILE = "directed_hostile"
REPEATED = "repeated"
EXPRESSION_ONLY = "expression_only"
RULES = (ALWAYS, DIRECTED, DIRECTED_HOSTILE, REPEATED, EXPRESSION_ONLY)

# Same phrase this many times in 10 minutes (detection/llm_semantic.py
# RepetitionTracker window) satisfies the rule.
HOSTILE_REPEAT_COUNT = 2
REPEATED_RULE_COUNT = 3

SELF_HARM_ACTION = "action_needed:self_harm"

# Family insults with one of these are HIGH, like our "severe" slurs.
VULGAR_TOKENS = frozenset({
    "yawa", "yawaa", "yawaon", "pisti", "piste", "pisteng", "atay", "giatay",
    "bilat", "lubot", "oten", "otin", "puta", "putang", "putangina", "tangina",
    "kayat", "iyot", "pakyu", "punyeta", "pokpok", "hindot", "kantot", "burat",
    "gago", "gaga", "ulol", "tarantado", "inamo", "fuck", "fucking", "fucker",
    "motherfucker", "bitch", "whore", "slut", "shit",
})

# One-word answers inside a multi-sentence line ("Kinsay nag-utot? Siya!")
# are not the insult; they are never matched on their own.
_GENERIC_SEGMENTS = frozenset({
    "siya", "wala", "ikaw", "him", "her", "you", "ako", "kinsa", "sino", "oh",
    "uy", "oy", "hoy", "ha", "haha", "hahaha", "you you", "ikaw ikaw",
})


def fold(text: object) -> str:
    """Normalization from _meta.normalize_before_patterns.

    Lowercase, accents folded, punctuation dropped (apostrophes inside words
    kept), 3+ repeated letters collapsed to 2.
    """

    value = unicodedata.normalize("NFKD", str(text or "").lower())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"(.)\1{2,}", r"\1\1", value)
    return normalize_transcript(value.replace("-", " "))


# A bare reference to someone's family ("Imong mama!", "Nanay mo!", "Your
# mom!") is everyday talk ("Kumusta imong mama?", "Your mom is here"): context
# only, like the v5 pattern imong_mama_any.
_KIN = frozenset({
    "mama", "mamah", "papa", "nanay", "tatay", "inahan", "amahan", "mommy",
    "mom", "mum", "mother", "dad", "daddy", "father", "mami", "papi", "lola",
    "lolo", "ina", "ama", "mudra", "pudra", "mama's", "momma",
})
_KIN_POSSESSIVE = frozenset({
    "imong", "imo", "imung", "imu", "nimo", "nimu", "mo", "your", "ur", "yo",
    "ninyo", "niyo", "inyong", "inyo", "ng", "sa", "ang", "si",
})


def bare_kin_reference(text: str) -> bool:
    tokens = text.split()
    return bool(tokens) and bool(set(tokens) & _KIN) and set(tokens) <= (_KIN | _KIN_POSSESSIVE)


def _spelling_key(text: str) -> str:
    key = text.replace(" ", "").replace("'", "").replace("u", "o").replace("e", "i")
    return re.sub(r"(.)\1+", r"\1", key)


def level_for(severity: int, category: str, text: str) -> str:
    if severity >= 4:
        return "HIGH"
    if severity == 3:
        if category == "lgbt_slur":
            return "HIGH"
        if category == "family" and set(text.split()) & VULGAR_TOKENS:
            return "HIGH"
        return "MEDIUM"
    if severity == 2:
        return "MEDIUM"
    return "LOW"


@dataclass(frozen=True, slots=True)
class V5Phrase:
    text: str          # normalized matching text
    original: str      # sentence as written in the JSON
    lang: str
    category: str
    severity: int      # JSON 1-5
    level: str         # LOW / MEDIUM / HIGH
    rule: str
    source: str        # "draft" or a URL
    needs_context: bool

    @property
    def action(self) -> str | None:
        return SELF_HARM_ACTION if self.severity == 5 or self.category == "self_harm" else None


@dataclass(frozen=True, slots=True)
class V5Pattern:
    id: str
    rule: str
    severity: int
    level: str
    regex: re.Pattern
    category: str


@dataclass(frozen=True, slots=True)
class V5Data:
    phrases: dict            # text -> V5Phrase (after in-file dedupe)
    raw_count: int
    exact_duplicates: int    # same text as written
    normalized_duplicates: int  # same text after normalization (incl. exact)
    multi_sentence: int      # lines split into separate matchable sentences
    patterns: tuple          # accepted V5Pattern
    rejected_patterns: dict  # id -> reason
    safe_sentences: tuple    # (text, risky_word, lang)
    markers: tuple
    asr_variants: dict       # heard -> canonical


_PATTERN_CATEGORY = {
    "threat": "threat", "extortion": "threat", "self_harm": "self_harm",
    "slur": "lgbt_slur", "bakla": "lgbt_slur", "bayot": "lgbt_slur",
    "esmiringhoy": "hygiene", "bahog": "hygiene", "amoy": "hygiene",
}


def _pattern_category(pattern_id: str) -> str:
    for key, category in _PATTERN_CATEGORY.items():
        if key in pattern_id:
            return category
    return "family"


def _segments(text: str) -> list[str]:
    """Matchable sentences of one line; questions and one-word answers drop."""

    pieces = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if len(transcript_token_segments(text)) <= 1:
        return [fold(text)]
    out = []
    for piece in pieces:
        folded = fold(piece)
        if not folded or piece.rstrip().endswith("?") or folded in _GENERIC_SEGMENTS:
            continue
        out.append(folded)
    return list(dict.fromkeys(out))


def everyday_sentences() -> tuple[str, ...]:
    """Every sentence that must never alert: yaml everyday + v5 safe."""

    lexicon = tuple(text for root in LEXICON.roots for text in root.everyday)
    return lexicon + tuple(item[0] for item in _data().safe_sentences)


def _vet_patterns(raw_patterns, never_match) -> tuple[tuple, dict]:
    accepted, rejected = [], {}
    for item in raw_patterns:
        pattern_id = str(item.get("id"))
        try:
            regex = re.compile(item["regex"])
        except (re.error, KeyError, TypeError) as exc:
            rejected[pattern_id] = f"does not compile: {exc}"
            continue
        rule = item.get("rule")
        if rule not in RULES:
            rejected[pattern_id] = f"unknown rule {rule!r}"
            continue
        hits = [text for text in never_match if regex.search(fold(text))]
        if hits:
            rejected[pattern_id] = f"matches safe/everyday: {hits[0]!r}"
            continue
        severity = int(item.get("severity") or 2)
        category = _pattern_category(pattern_id)
        accepted.append(V5Pattern(
            id=pattern_id, rule=rule, severity=severity,
            level=level_for(severity, category, ""), regex=regex, category=category,
        ))
    return tuple(accepted), rejected


def load_v5(path: str | Path | None = None) -> V5Data:
    data = json.loads(Path(path or V5_PATH).read_text(encoding="utf-8"))
    raw = data.get("phrases") or []
    exact = len(raw) - len({str(p["text"]).strip() for p in raw})
    folded_texts = [fold(p["text"]) for p in raw]
    normalized = len(raw) - len(set(folded_texts))
    phrases: dict[str, V5Phrase] = {}
    multi = 0
    for item in raw:
        segments = _segments(str(item["text"]))
        if len(segments) != 1 or segments[0] != fold(item["text"]):
            multi += 1
        severity = int(item.get("severity") or 2)
        category = str(item.get("category") or "")
        for text in segments:
            if not text:
                continue
            phrase = V5Phrase(
                text=text,
                original=str(item["text"]),
                lang=str(item.get("lang") or ""),
                category=category,
                severity=severity,
                level=level_for(severity, category, text),
                rule=(
                    EXPRESSION_ONLY if bare_kin_reference(text)
                    else str(item.get("trigger_rule") or DIRECTED_HOSTILE)
                ),
                source=str(item.get("source") or "draft"),
                needs_context=bool(item.get("needs_context")),
            )
            old = phrases.get(text)
            # Duplicates: keep the most severe entry.
            if old is None or phrase.severity > old.severity:
                phrases[text] = phrase
    safe = tuple(
        (str(s["text"]), str(s.get("risky_word") or ""), str(s.get("lang") or ""))
        for s in data.get("safe_sentences") or ()
    )
    meta = data.get("_meta") or {}
    never_match = tuple(text for root in LEXICON.roots for text in root.everyday) + tuple(
        item[0] for item in safe
    )
    patterns, rejected = _vet_patterns(data.get("patterns") or (), never_match)
    variants = {}
    for canonical, heard_list in (meta.get("asr_spelling_variants") or {}).items():
        target = fold(canonical)
        for heard in heard_list or ():
            heard = fold(heard)
            if heard and heard != target:
                variants[heard] = target
    return V5Data(
        phrases=phrases,
        raw_count=len(raw),
        exact_duplicates=exact,
        normalized_duplicates=normalized,
        multi_sentence=multi,
        patterns=patterns,
        rejected_patterns=rejected,
        safe_sentences=safe,
        markers=tuple(dict.fromkeys(fold(m) for m in meta.get("directed_markers") or ())),
        asr_variants=variants,
    )


@lru_cache(maxsize=1)
def _data() -> V5Data:
    return load_v5()


def __getattr__(name):
    # ``V5`` loads on first use (after detection.transcript_quality exists).
    if name == "V5":
        return _data()
    raise AttributeError(name)

# Phrases that the existing lexicon/blacklist already has; set by
# model/blacklist.py. Those keep the existing rules.
_LEGACY: frozenset[str] = frozenset()


def register_legacy(terms) -> None:
    global _LEGACY, _REGISTERED
    _LEGACY = frozenset(terms)
    _REGISTERED = True
    meta.cache_clear()


def asr_mishearings() -> dict:
    """ASR spellings to add as explicit mishearings.

    o/u, e/i spellings of a term the existing lists hold ("patyun tika",
    "bugo") are already trusted aliases of the sound-alike matcher; an
    explicit mishearing would weaken them, so only the rest are added.
    """

    return {
        heard: term for heard, term in _data().asr_variants.items()
        if not (term in _LEGACY and _spelling_key(heard) == _spelling_key(term))
    }


def active_phrases() -> dict:
    """v5 phrases that are new (not already in the existing lists)."""

    return {text: p for text, p in _data().phrases.items() if text not in _LEGACY}


_REGISTERED = False


def _ensure_legacy() -> None:
    # model/blacklist.py registers the existing lists on import.
    if not _REGISTERED:
        import model.blacklist  # noqa: F401


@lru_cache(maxsize=4096)
def meta(term: str):
    """V5Phrase or V5Pattern for a matched term, else None (existing rules)."""

    _ensure_legacy()
    text = " ".join(str(term or "").lower().split())
    if not text or text in _LEGACY:
        return None
    phrase = _data().phrases.get(text)
    if phrase is not None:
        return phrase
    folded = fold(text)
    for pattern in _data().patterns:
        if pattern.regex.fullmatch(folded):
            return pattern
    return None


def match_patterns(transcript: object) -> list[str]:
    """Text spans the accepted patterns find, per sentence (never across one)."""

    hits = []
    for segment in transcript_token_segments(transcript):
        text = fold(" ".join(segment))
        for pattern in _data().patterns:
            for found in pattern.regex.finditer(text):
                span = " ".join(found.group(0).split())
                if span and span not in hits:
                    hits.append(span)
    return hits
