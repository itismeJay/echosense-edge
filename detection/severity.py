"""Authoritative, explainable severity rules for edge alert decisions.

Severity describes observable evidence in one finalized event. It does not
confirm bullying, intent, guilt, danger, or speaker identity.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from detection import lexicon_v5
from detection.lexicon import (
    LEXICON,
    REQUEST as _LEX_REQUEST,
    SELF_HARM as _LEX_SELF_HARM,
    SEVERE as _LEX_SEVERE,
    THREAT as _LEX_THREAT,
)


LOW = "LOW"
MEDIUM = "MEDIUM"
HIGH = "HIGH"
SEVERITY_LEVELS = (LOW, MEDIUM, HIGH)
SEVERITY_ORDER = {LOW: 0, MEDIUM: 1, HIGH: 2}

# These values are unchanged from detection/thresholds.py. They live here
# because duration is one input to the authoritative severity calculator.
SEVERITY_HIGH_DURATION = 7.0
SEVERITY_MEDIUM_DURATION = 4.0

# A target word (ka/mo/you...) counts only this many words from the insult.
TARGET_WINDOW_TOKENS = 3


# Observable phrase categories. These are exact normalized monitored terms,
# never statements about the speaker's intent.
SELF_HARM_DIRECTIVES = frozenset({
    "kill yourself",
    "go kill yourself",
    "go die",
    "magpakamatay ka",
    "patay ka na sana",
}) | LEXICON.texts(_LEX_SELF_HARM)

THREAT_LIKE_PHRASES = frozenset({
    "kill you",
    "patyon tika",
    "patyon ka nako",
    "papatayin kita",
    "mamamatay ka",
    "gusto kag sumbagay",
    "suwayi rag duol",
    "sumbagay ta",
    "bungoan tika",
    "suntukan ta",
    "sampalan tika",
    "bunalan tika",
    "bunalan ka nako",
    "sumbagon tika",
    "patyon taka",
    "tadyakan tika",
    "tadyakan taka",
    "sagpaon tika",
    "sagpaon taka",
    "kulatahon tika",
    "sumbagon taka",
    "sumbagon ka nako",
    "bunalan taka",
    "sipaon tika",
    "sipaon taka",
    "hulata ko sa gawas",
    # Pressure not to report bullying: treated as a threat signal.
    "ayaw pagsumbong",
    "lagot ka", "lagot ka sa akin", "lagot ka sa'kin", "lagot ka sa kin",
    "bubugbugin kita", "bubugbugin ka", "bugbugin kita",
    "susuntukin kita", "susuntukin ka", "sasapakin kita",
    "suntukin kita", "suntukin ka", "sapakin kita", "sapakin ka",
    "watch out after school", "watch out after class",
    "bugbugon tika", "bugbugon taka", "bugbugon ka nako", "bugbogon tika",
    "ayaw mong masaktan", "gusto mong masaktan", "gusto mo bang masaktan",
    "gusto mong masuntok", "gusto mo bang masuntok",
    "gusto mong masampal", "gusto mo bang masampal",
    "beat you up", "i'll hurt you", "i ll hurt you", "i'll hit you", "i ll hit you",
    "you're dead", "you re dead",
}) | LEXICON.texts(_LEX_THREAT)

SEVERE_DIRECT_HARASSMENT_TERMS = frozenset({
    "yawa",
    "giatay",
    "giatay ka",
    "yawaa",
    "bayot ka",
    "bilat",
    "kayat",
    "putangina",
    "putang ina",
    "tang ina",
    "tangina",
    "pakyu",
    "puta",
    "anak ng puta",
    "anak og puta",
    "pesteng yawa",
    "monggi",
    "retard",
    "uling",
    "murag uling",
    "agta",
    "kulisap ang buhok",
    "mukha kang unggoy",
}) | LEXICON.texts(_LEX_SEVERE)

# Slurs (bayot, lakin-on, babayeon, negro) and money/baon extortion from the
# lexicon: HIGH whenever said, unless negated or instructional.
LEXICON_SEVERE_TERMS = LEXICON.texts(_LEX_SEVERE)
# Money/baon extortion only (subset of the above): always HIGH in fusion.
EXTORTION_TERMS = frozenset(
    phrase.text for phrase in LEXICON.phrases if phrase.root == "extortion"
)
# Pushy "friend" requests (copy my homework, buy me snacks, do my cleaning):
# MEDIUM even with no "you" word ("palita ko og snacks").
LEXICON_REQUEST_TERMS = LEXICON.texts(_LEX_REQUEST)

# Social exclusion: MEDIUM even about a third person ("ayaw siya pasakya",
# "dili ta mokuyog niya", "huwag mo siyang isali"). Phrases with an everyday
# meaning ("layo diri ang balay") stay in DESCRIPTIVE_TERMS and are
# subtracted below, so they still need a target or angry tone.
_CURATED_EXCLUSION_TERMS = frozenset({
    # Bisaya
    "walay ganahan nimo", "dili ka gusto sa tanan", "dili ka gusto",
    "uli sa inyo oy", "dili ka among friend", "exclude na ta siya",
    "ayaw siya apila", "ayaw siya iapil", "ayaw pagpakita diri",
    "wala kay labot", "dili ka among barkada", "pahawa diri", "dili ka apil",
    "walay gustong makig uban sa imo",
    # Tagalog
    "wala kang amigo",
    # English
    "nobody cares", "you don't belong", "you don t belong",
})
SOCIAL_EXCLUSION_REASON = "Social exclusion"

MEDIUM_DIRECT_HARASSMENT_TERMS = frozenset({
    "bogo",
    "bugok",
    "bulok",
    "buang",
    "buang ka",
    "buang kaayo",
    "amaw",
    "amaw ka",
    "amawa",
    "buanga",
    "bogoa",
    "animala",
    "ulaga",
    "ulaga ka",
    "buwang",
    "walay utok",
    "hinay ug utok",
    "mananap ka",
    "pisti ka",
    "gago",
    "gaga",
    "bobo",
    "tanga",
    "ulol",
    "way utok",
    "walang kwenta",
    "wala kang kwenta",
    "walay gustong makig uban sa imo",
    "isuka ka sa imuhang mama",
    "worthless",
    "inutil",
    "bugits",
    "bogo kaayo",
    "bulok man ka",
    "tambokikoy",
    "murag litson",
    "murag ungo",
    "nawong mo murag ungo",
    "itom kaayo murag uling",
    "dakog ulo walay laman",
    "ang pangit ng mukha mo",
    "nobody likes you",
    "you are worthless",
    "dakog ilong",
    "away ta",
})

LOW_RISK_MONITORED_TERMS = frozenset({
    "pangit",
    "tambok",
    "itom",
    "putot",
    "baho",
    "pikon",
    "sumbong",
    "hilak nasad",
    "iiyak na yan",
    "ugly",
    "fat",
    "crybaby",
    "loser",
    "freak",
    "ampon",
    "luod kaayo ka",
    "dakog dunggan",
    "pango",
    "niwang",
    "pandak",
    "malaking ilong",
    "malaking tenga",
})

# Vulgar insults that are bullying even when not aimed with ka/mo or shouted.
# They are at least MEDIUM; negated or self-directed use is still held LOW.
MEDIUM_FLOOR_TERMS = frozenset({
    "bahog baba",
    "baho og baba",
    "baho ug baba",
    "baho imong baba",
    "baho kaayo imong baba",
    "ka baho sa imong baba",
})

# Soft, descriptive words ("ugly", "too short", "fat") that are everyday
# speech about things and people. An incident made only of these is sent
# only when aimed at someone (ka/mo/ikaw/you...) or said in a time-linked
# aggressive tone; see detection/fusion.py. Hard insults, slurs, threats and
# self-harm terms are never in this set.
DESCRIPTIVE_TERMS = frozenset(LOW_RISK_MONITORED_TERMS | {
    "pangid",
    "panget",
    "baduy",
    "jologs",
    "too short",
    "short",
    "small",
    "tall",
    "thin",
    "skinny",
    "chubby",
    "dark",
    "taba",
    "mataba",
    "itim",
    "liit",
    "gamay",
    "taas",
    "kalansay",
    "duling",
    "kulot",
    "hugaw",
    "dugyot",
    # Grade 6 Bisaya body/poverty words: everyday as descriptions ("itom
    # nga lapis", "tambok nga manok", "adobong baboy"), bullying when aimed.
    "tambok",
    "itom",
    "pandak",
    "niwang",
    "pangit",
    "baho",
    "buktot",
    "bungi",
    "pobre",
    "kutohon",
    "baboy",
    "leche",
    # Everyday words that insult only in an aimed phrase: "itom nga lapis",
    # "arte nga project", "samok kaayo ang dalan", "animal sa zoo". The
    # aimed lexicon forms ("negro ka", "ka-arte nimo") still alert.
    "arte",
    "samok",
    "animal",
    "negro",
    "negra",
    # Personality words describe characters and siblings too ("hilakon
    # pa ang akong manghod", "hambog ang karakter sa istorya").
    "hilakon",
    "hambog",
    "pikon",
    "sipsip",
    "pabibo",
    # "Shut up! No way, you won?" is surprise, not an attack.
    "shut up",
    "papansin",
    "kuripot",
    # Everyday phrases ("walay kwarta ko", "ayaw ug duol sa kalayo",
    # "layo diri ang balay"): exclusion only when aimed or shouted.
    "walay kwarta",
    "layo diri",
    "ayaw ug duol",
    "dakog tiyan",
    "dako og tiyan",
    # Everyday nouns that insult only when aimed: charcoal, lice, a big nose
    # ("itom ang uling", "tambal sa kuto", "dakog ilong ang elepante").
    "uling",
    "kuto",
    "dakog ilong",
    "palayo diri",
    "weird",
    "slow",
    "lazy",
})

SOCIAL_EXCLUSION_TERMS = frozenset(
    _CURATED_EXCLUSION_TERMS
    | frozenset(
        phrase.text
        for root in LEXICON.roots
        if root.name == "exclusion"
        for phrase in root.phrases
    )
) - DESCRIPTIVE_TERMS

HIGH_SEVERITY_TERMS = frozenset(
    SELF_HARM_DIRECTIVES
    | THREAT_LIKE_PHRASES
    | SEVERE_DIRECT_HARASSMENT_TERMS
)
MEDIUM_SEVERITY_TERMS = MEDIUM_DIRECT_HARASSMENT_TERMS
LOW_SEVERITY_TERMS = LOW_RISK_MONITORED_TERMS

_DIRECT_TARGET_TOKENS = frozenset({
    "ka",
    "kaw",
    "mo",
    "ikaw",
    "imo",
    "imong",
    "nimo",
    # Bisaya "you" forms, plural and joined with "ug" (kag = ka ug):
    # "mura kag baboy", "tamboka ninyo", "dakoa nimog tiyan".
    "nimong",
    "kamo",
    "ninyo",
    "niyo",
    "ninyong",
    "inyo",
    "inyong",
    "kag",
    "mog",
    "nimog",
    "ninyog",
    # Bisaya "I ... you" and Davao/texting spellings: "patyon tika",
    # "sumbagon taka", "imung nawong", "kanimo".
    "tika",
    "taka",
    "imu",
    "imung",
    "imuha",
    "imuhang",
    "imoha",
    "imohang",
    "nimu",
    "nimung",
    "kanimo",
    "kanimu",
    # Tagalog: "ikaw/ka/mo" above, plus "iyo/iyong/kayo".
    "iyo",
    "iyong",
    "kayo",
    "you",
    "your",
    "you're",
    "youre",
    "yours",
    "ur",
    "u",
    # Tagalog "ka/mo/kayo" + linker: "wala kang tatay", "ang baho mong paa".
    "kang",
    "mong",
    "kayong",
    # A4 v5 _meta.directed_markers: "said TO or ABOUT a person".
    "siya",
    "niya",
    "classmate",
})

# Intensifiers/articles that may sit between the target word and the insult:
# "you're such a fucking idiot", "ur so dumb", "ikaw talaga ay tanga",
# "bogo gyud kaayo ka". Skipped when measuring the target distance only.
_TARGET_FILLERS = frozenset({
    # English
    "so", "such", "a", "an", "really", "very", "fucking", "fuckin", "freaking",
    "freakin", "frickin", "damn", "total", "totally", "complete", "absolute",
    "big", "little", "are", "is", "re", "just", "being", "too", "the", "one",
    # Bisaya / Davao
    "kaayo", "gyud", "jud", "gid", "man", "lagi", "baya", "bitaw", "sad",
    "pud", "sab", "ra", "na", "oy", "uy", "ba", "pa", "diay", "bya",
    # Tagalog
    "talaga", "napaka", "sobrang", "sobra", "naman", "nga", "ay", "pala",
})

# Context rules that keep mild/medium terms at LOW. They never apply to
# threat-like, self-harm, or severe terms.
_SELF_DIRECTED_TOKENS = frozenset({
    # Bisaya / Davao
    "ko", "ako", "akoa", "nako", "akong", "akoang", "nakong", "kaugalingon",
    # Tagalog
    "akin", "aking", "sarili",
    # English
    "i'm", "im", "me", "myself",
    # "We/us/our" (A4 v5 safe sentences: "Buang-buang ra ta, hahaha",
    # "Gago, ang galing ng laro natin!"): about the group, not aimed.
    "ta", "kita", "nato", "ato", "atong", "natong", "kami", "namo",
    "among", "natin", "tayo", "atin", "ating", "namin",
    "we", "us", "our", "we're",
})
_SELF_DIRECTED_SEQUENCES = (("i", "am"),)
_NEGATION_TOKENS = frozenset({
    "huwag", "wag", "ayaw", "don't", "dont", "bawal",
})
_NEGATION_SEQUENCES = (
    ("do", "not"),
    ("hindi", "dapat"),
    ("stop", "saying"),
)
_OBJECT_ARTICLES = frozenset({"yung", "ang", "ning", "kining", "kanang", "the"})
# Things, not people. Deliberately an allowlist: an unknown noun (possibly a
# classmate's name) is never treated as an object.
_OBJECT_NOUNS = frozenset({
    "game", "games", "question", "questions", "test", "tests", "thing",
    "things", "quiz", "exam", "homework", "assignment", "project", "lesson",
    "movie", "show", "song", "video", "joke", "rule", "rules", "idea",
    "phone", "computer", "app", "wifi", "internet", "signal", "book",
    "laro", "tanong", "pagsusulit", "sagot", "aralin", "takdang",
    "dula", "pangutana", "libro", "kanta",
    # School things (A4 v5: "This stupid pencil broke").
    "pencil", "lapis", "pen", "ballpen", "paper", "papel", "notebook",
    "eraser", "ruler", "bag", "chair", "table", "lamesa", "door", "pultahan",
    "printer", "laptop", "cellphone", "selpon", "ball", "bola",
})
_WORD_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def normalize_severity(value: object, *, default: str = LOW) -> str:
    """Normalize legacy lowercase inputs to the internal uppercase contract."""

    normalized = str(value or "").strip().upper()
    return normalized if normalized in SEVERITY_ORDER else default


def max_severity(*values: object) -> str:
    """Return the strongest valid severity, accepting legacy lowercase values."""

    normalized = [normalize_severity(value) for value in values]
    return max(normalized, key=SEVERITY_ORDER.__getitem__, default=LOW)


def severity_from_confidence(confidence: float) -> str:
    """Compatibility rule for legacy callers that only have a confidence value."""

    if confidence >= 0.85:
        return HIGH
    if confidence >= 0.70:
        return MEDIUM
    return LOW


def severity_from_duration(duration: float) -> str:
    """Return the unchanged duration-only severity floor."""

    if duration >= SEVERITY_HIGH_DURATION:
        return HIGH
    if duration >= SEVERITY_MEDIUM_DURATION:
        return MEDIUM
    return LOW


def _normalize_term(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


_YOUR_FORMS = frozenset({"imong", "imo", "nimo", "inyong", "inyo", "ninyo", "niyo"})


_EXCLAMATION_STARTERS = frozenset({
    "hala", "uy", "oy", "hoy", "ay", "wow", "grabe", "abi", "ambot", "sus",
})


def _target_tokens(tokens) -> set:
    """Target words, except the exclamative "ka" in "ka itom sa langit"
    (how dark the sky): "ka ADJ sa/ang X" where X is not "your"."""

    tokens = list(tokens)
    found = set()
    for index, token in enumerate(tokens):
        if token not in _DIRECT_TARGET_TOKENS:
            continue
        if (
            token == "ka"
            # Exclamative only at the start ("Ka itom sa langit!", "Hala, ka
            # init sa adlaw"); after a verb it is "you": "Pinulot ka lang sa
            # basurahan".
            and (index == 0 or tokens[index - 1] in _EXCLAMATION_STARTERS)
            and index + 2 < len(tokens)
            and tokens[index + 2] in ("sa", "ang")
            and (index + 3 >= len(tokens) or tokens[index + 3] not in _YOUR_FORMS)
        ):
            continue
        found.add(token)
    return found


def has_direct_target_evidence(transcript: object, terms: Iterable[object] = ()) -> bool:
    """Target wording (ka/mo/you...) aimed at a monitored term.

    With ``terms``, the target word must sit within ``TARGET_WINDOW_TOKENS``
    of a term occurrence: "bogo ka" is aimed, but in "si Bogo ... diho
    igasulti nimo" the "nimo" ten words later is not. If no term can be
    located in the text, the whole utterance counts (legacy behaviour).
    """

    raw_tokens = _tokens(transcript)
    if not raw_tokens:
        return False
    term_token_lists = []
    for term in (_normalize_term(item) for item in terms or ()):
        term_tokens = tuple(
            token for token in _tokens(term) if token not in _TARGET_FILLERS
        ) if term else ()
        if term_tokens:
            term_token_lists.append(term_tokens)
    found_any = False
    # The window never crosses a sentence: in "Shut up! No way, you won?"
    # the "you" is not aimed at "shut up".
    for sentence in _SENTENCE_SPLIT.split(str(transcript or "")):
        # Distance ignores intensifiers ("you're such a fucking idiot"); the
        # exclamative check in _target_tokens still sees the original order.
        tokens = tuple(
            token for token in _tokens(sentence) if token not in _TARGET_FILLERS
        )
        for term_tokens in term_token_lists:
            for start in _sequence_positions(tokens, term_tokens):
                found_any = True
                end = start + len(term_tokens)
                window = tokens[max(0, start - TARGET_WINDOW_TOKENS):end + TARGET_WINDOW_TOKENS]
                if _target_tokens(window):
                    return True
    if not found_any:
        return bool(_target_tokens(raw_tokens))
    return False


_SENTENCE_SPLIT = re.compile(r"[.!?;]+")


def _tokens(text: object) -> tuple[str, ...]:
    normalized = str(text or "").lower().replace("\u2019", "'")
    return tuple(_WORD_PATTERN.findall(normalized))


def _sequence_positions(tokens, sequence):
    length = len(sequence)
    return [
        index
        for index in range(len(tokens) - length + 1)
        if tokens[index:index + length] == sequence
    ]


def _term_positions(tokens, terms):
    positions = []
    for term in terms:
        positions.extend(_sequence_positions(tokens, tuple(_tokens(term))))
    return sorted(positions)


def _max_term_occurrences(tokens, terms) -> int:
    return max(
        (len(_sequence_positions(tokens, tuple(_tokens(term)))) for term in terms),
        default=0,
    )


def _context_downgrade(tokens, terms) -> str | None:
    """Explain why mild/medium terms are not directed at a person, if so."""

    positions = _term_positions(tokens, terms)
    if not positions:
        return None
    first = positions[0]
    if any(token in _NEGATION_TOKENS for token in tokens[:first]) or any(
        index < first
        for sequence in _NEGATION_SEQUENCES
        for index in _sequence_positions(tokens, sequence)
    ):
        return "negated_or_instructional"
    if _target_tokens(tokens):
        return None
    if set(tokens) & _SELF_DIRECTED_TOKENS or any(
        _sequence_positions(tokens, sequence)
        for sequence in _SELF_DIRECTED_SEQUENCES
    ):
        return "self_directed"
    for term in terms:
        term_tokens = tuple(_tokens(term))
        for index in _sequence_positions(tokens, term_tokens):
            after = tokens[index + len(term_tokens):index + len(term_tokens) + 2]
            if after[:1] and after[0] in _OBJECT_NOUNS:
                return "about_object"
            if (
                len(after) == 2
                and after[0] in _OBJECT_ARTICLES
                and after[1] in _OBJECT_NOUNS
            ):
                return "about_object"
    return None


@dataclass(frozen=True, slots=True)
class SeverityDecision:
    level: str
    reasons: tuple[str, ...]
    term_categories: dict[str, tuple[str, ...]]
    supporting_evidence: tuple[str, ...]
    context_downgrade: str | None = None
    # Set when only A4 v5 phrases matched and their trigger rule is not met
    # (e.g. "repeated" heard once): logged locally, never sent.
    hold: str | None = None
    # One plain-language line for teachers, e.g. "Insult aimed at someone,
    # said angrily (shouting detected)".
    summary: str = ""

    def evidence(self) -> dict:
        return {
            "level": self.level,
            "reasons": list(self.reasons),
            "term_categories": {
                category: list(terms)
                for category, terms in self.term_categories.items()
            },
            "supporting_evidence": list(self.supporting_evidence),
        }


def is_targeted(monitored_terms: Iterable[object], transcript: object) -> bool:
    """Direct-target wording (ka/mo/ikaw/you...) not negated/self/object."""

    terms = [
        term
        for term in (_normalize_term(item) for item in monitored_terms or ())
        if term
    ]
    if not terms or not has_direct_target_evidence(transcript, terms):
        return False
    return _context_downgrade(_tokens(transcript), terms) is None


_CONTEXT_SUMMARY = {
    "self_directed": "Word said about oneself, not aimed at anyone",
    "negated_or_instructional": "Word negated or quoted, not aimed at anyone",
    "about_object": "Word about a thing, not a person",
}


_V5_SUMMARY = {
    lexicon_v5.ALWAYS: "Bullying phrase",
    lexicon_v5.DIRECTED: "Bullying phrase aimed at someone",
    lexicon_v5.DIRECTED_HOSTILE: "Hostile phrase aimed at someone",
    lexicon_v5.REPEATED: "Phrase repeated 3+ times in 10 minutes",
}


_VOCATIVE_TOKENS = frozenset({"hoy", "hey", "oi", "oy hoy"})


_SLUR_FILLERS = frozenset({
    "hoy", "uy", "oy", "oi", "hey", "ha", "haha", "hehe", "ay", "lol", "pa",
    "man", "gyud", "jud", "kaayo", "talaga", "so", "such", "a",
})
# Reasons that already count repetition: fusion skips its +1 for "3 times
# in 10 minutes" on them, so a repeat raises the level only once.
V5_REPEAT_REASONS = frozenset({
    "v5_rule:repeated_3x_10min",
    "v5_rule:directed_hostile_repeated",
    "v5_rule:slur_repeated",
})


def _said_alone(term, transcript) -> bool:
    """The phrase is a whole sentence by itself: "Bakla!", "Hoy, bayot!"."""

    term_tokens = tuple(_tokens(term))
    for sentence in _SENTENCE_SPLIT.split(str(transcript or "")):
        tokens = tuple(t for t in _tokens(sentence) if t not in _SLUR_FILLERS)
        if tokens and tokens == tuple(t for t in term_tokens if t not in _SLUR_FILLERS):
            return True
    return False


def _v5_outcome(item, term, tokens, transcript, *, targeted_any, angry_tone,
                laughter_present, repeat_count):
    """(status, level, reason) for one A4 v5 term: alert / hold."""

    rule = item.rule
    if rule == lexicon_v5.EXPRESSION_ONLY:
        return "hold", LOW, "v5_hold:expression_only"
    if rule == lexicon_v5.ALWAYS:
        return "alert", item.level, "v5_rule:always"
    if rule == lexicon_v5.REPEATED:
        if repeat_count >= lexicon_v5.REPEATED_RULE_COUNT:
            return "alert", item.level, "v5_rule:repeated_3x_10min"
        return "hold", LOW, "v5_hold:repeated_needs_3x"
    context = _context_downgrade(tokens, [term])
    aimed = (
        has_direct_target_evidence(transcript, [term]) or targeted_any
        # Calling someone by it: "Hoy esmiringhoy!", "Hey fatso".
        or bool(set(tokens) & _VOCATIVE_TOKENS)
    ) and context is None
    repeated = (
        repeat_count >= lexicon_v5.HOSTILE_REPEAT_COUNT
        or len(_sequence_positions(tokens, tuple(_tokens(term)))) >= 2
    )
    if item.category == "lgbt_slur" and context is None:
        # Slurs: MEDIUM said alone ("Bakla!"), HIGH aimed or repeated.
        if aimed:
            return "alert", HIGH, "v5_rule:slur_aimed"
        if repeated:
            return "alert", HIGH, "v5_rule:slur_repeated"
        if _said_alone(term, transcript):
            return "alert", MEDIUM, "v5_rule:slur_alone"
    if not aimed:
        return "hold", LOW, f"v5_hold:{rule}_not_aimed"
    if rule == lexicon_v5.DIRECTED:
        return "alert", item.level, "v5_rule:directed"
    # directed_hostile, aimed: MEDIUM like any aimed insult; angry tone or a
    # repeat raises it to HIGH (laughter = mocking, stays MEDIUM), as in the
    # existing aimed-insult rule.
    level = max_severity(item.level, MEDIUM)
    if angry_tone:
        return "alert", HIGH, "v5_rule:directed_hostile_angry_tone"
    if repeated:
        return "alert", HIGH, "v5_rule:directed_hostile_repeated"
    if laughter_present:
        return "alert", level, "v5_rule:directed_hostile_laughter"
    return "alert", level, "v5_rule:directed_hostile_aimed"


def calculate_severity(
    monitored_terms: Iterable[object],
    *,
    transcript: object = "",
    duration: float = 0.0,
    repeated: bool = False,
    acoustic_aggressive: bool = False,
    laughter_present: bool = False,
    strong_acoustic: bool = False,
    angry_tone: bool = False,
    angry_cues: Iterable[str] = (),
    repeat_count: int = 0,
) -> SeverityDecision:
    """Existing policy plus the A4 v5 trigger rules (detection/lexicon_v5.py).

    Terms the existing lists know go through ``_existing_severity``. New v5
    terms follow their own rule; their mapped level is a floor when the rule
    is met, LOW + needs_review for an aimed directed_hostile phrase without
    a hostility cue, and ``hold`` (not sent) otherwise. ``repeat_count`` is
    how often the same phrase was heard in the last 10 minutes (this one
    included).
    """

    terms = tuple(dict.fromkeys(
        term
        for term in (_normalize_term(item) for item in monitored_terms or ())
        if term
    ))
    kwargs = dict(
        transcript=transcript, duration=duration, repeated=repeated,
        acoustic_aggressive=acoustic_aggressive, laughter_present=laughter_present,
        strong_acoustic=strong_acoustic, angry_tone=angry_tone, angry_cues=angry_cues,
    )
    v5_items = {term: lexicon_v5.meta(term) for term in terms}
    v5_terms = [term for term, item in v5_items.items() if item is not None]
    if not v5_terms:
        return _existing_severity(terms, **kwargs)
    existing = [term for term in terms if v5_items[term] is None]
    tokens = _tokens(transcript)
    targeted_any = bool(existing) and has_direct_target_evidence(transcript, existing)
    outcomes = {
        term: _v5_outcome(
            v5_items[term], term, tokens, transcript,
            targeted_any=targeted_any, angry_tone=angry_tone,
            laughter_present=laughter_present,
            repeat_count=max(int(repeat_count or 0), 2 if repeated else 0),
        )
        for term in v5_terms
    }
    base = _existing_severity(existing, **kwargs) if existing else None
    active = [term for term in v5_terms if outcomes[term][0] != "hold"]

    reasons = list(base.reasons) if base else []
    supporting = list(base.supporting_evidence) if base else []
    categories = dict(base.term_categories) if base else {}
    level = base.level if base else LOW
    summary = base.summary if base else ""
    reasons.extend(outcomes[term][2] for term in v5_terms)
    for term in active:
        item = v5_items[term]
        status, term_level, _reason = outcomes[term]
        category = f"v5_{item.category}"
        categories[category] = tuple(dict.fromkeys(categories.get(category, ()) + (term,)))
        supporting.append(f"category:{item.category}")
        if isinstance(item, lexicon_v5.V5Phrase):
            supporting.append(f"term_source:{item.source}"[:120])
            supporting.append(f"term_lang:{item.lang}")
            if item.action:
                supporting.append(item.action)
        else:
            supporting.append(f"v5_pattern:{item.id}")
            supporting.append("term_source:draft")
            if item.severity >= 5 or item.category == "self_harm":
                supporting.append(lexicon_v5.SELF_HARM_ACTION)
        if status == "review":
            supporting.append("needs_review:true")
        if SEVERITY_ORDER[term_level] > SEVERITY_ORDER[level] or not summary:
            summary = (
                "Possible bullying phrase, needs review" if status == "review"
                else _V5_SUMMARY.get(item.rule, "Bullying phrase")
            )
        level = max_severity(level, term_level)
    hold = None
    if base is None and not active:
        hold = next(outcomes[term][2] for term in v5_terms)
        summary = "Phrase heard, trigger rule not met: not sent"
    return SeverityDecision(
        level=level,
        reasons=tuple(dict.fromkeys(reasons)),
        term_categories=categories,
        supporting_evidence=tuple(dict.fromkeys(supporting)),
        context_downgrade=base.context_downgrade if base else None,
        summary=summary,
        hold=hold,
    )


def _existing_severity(
    monitored_terms: Iterable[object],
    *,
    transcript: object = "",
    duration: float = 0.0,
    repeated: bool = False,
    acoustic_aggressive: bool = False,
    laughter_present: bool = False,
    strong_acoustic: bool = False,
    angry_tone: bool = False,
    angry_cues: Iterable[str] = (),
) -> SeverityDecision:
    """Severity policy: no monitored word, no alert. Tone alone never alerts.

    threat/self-harm term                     HIGH always
    self-directed / negated / about a thing   LOW
    targeted insult + angry tone              HIGH
    targeted insult repeated                  HIGH
    targeted insult (+ laughter = mocking)    MEDIUM
    untargeted word + angry tone              MEDIUM
    vulgar insult                             MEDIUM floor
    bare term, not targeted                   LOW

    ``angry_tone`` comes from detection/tone_vote.py (speech emotion = angry
    AND a shout/loudness cue). Loudness alone is never aggression:
    ``acoustic_aggressive`` and ``strong_acoustic`` (loud/YAMNet-only window
    flags) are accepted for legacy callers and only recorded as observations.
    ``duration`` is accepted for legacy callers and ignored.
    """

    terms = tuple(dict.fromkeys(
        term
        for term in (_normalize_term(item) for item in monitored_terms or ())
        if term
    ))
    categories = {
        "self_harm_directive": tuple(
            term for term in terms if term in SELF_HARM_DIRECTIVES
        ),
        "threat_like_phrase": tuple(
            term for term in terms if term in THREAT_LIKE_PHRASES
        ),
        "severe_direct_harassment": tuple(
            term for term in terms if term in SEVERE_DIRECT_HARASSMENT_TERMS
        ),
        "direct_harassment": tuple(
            term for term in terms if term in MEDIUM_DIRECT_HARASSMENT_TERMS
        ),
        "low_risk_monitored_term": tuple(
            term for term in terms if term in LOW_RISK_MONITORED_TERMS
        ),
        "vulgar_insult": tuple(
            term for term in terms if term in MEDIUM_FLOOR_TERMS
        ),
        "social_exclusion": tuple(
            term for term in terms if term in SOCIAL_EXCLUSION_TERMS
        ),
        "slur_or_extortion": tuple(
            term for term in terms if term in LEXICON_SEVERE_TERMS
        ),
        "pressure_request": tuple(
            term for term in terms if term in LEXICON_REQUEST_TERMS
        ),
        "extortion": tuple(
            term for term in terms if term in EXTORTION_TERMS
        ),
    }
    categories = {
        category: matched
        for category, matched in categories.items()
        if matched
    }

    def decision(level, reasons, supporting, summary, context=None):
        return SeverityDecision(
            level=level,
            reasons=tuple(dict.fromkeys(reasons)),
            term_categories=categories,
            supporting_evidence=tuple(dict.fromkeys(supporting)),
            context_downgrade=context,
            summary=summary,
        )

    if not terms:
        return decision(LOW, ["no_monitored_term"], [], "No monitored word")

    cues = ", ".join(dict.fromkeys(str(cue) for cue in angry_cues or () if cue))
    angrily = f"said angrily ({cues})" if cues else "said angrily"
    reasons = [f"term_category:{category}" for category in categories]
    if not categories:
        reasons.append("term_category:uncategorized_monitored_term")
    supporting: list[str] = []
    tokens = _tokens(transcript)
    if _max_term_occurrences(tokens, terms) >= 2:
        repeated = True
        supporting.append("repeated_within_utterance")
    direct_target = has_direct_target_evidence(transcript, terms)
    if direct_target:
        supporting.append("direct_target_pattern")
    if repeated:
        supporting.append("repeated_monitored_evidence")
    if angry_tone:
        supporting.append("angry_tone")
    if acoustic_aggressive or strong_acoustic:
        supporting.append("loudness_observed_not_used")
    if laughter_present:
        supporting.append("laughter_or_excitement_marker_present")

    if "self_harm_directive" in categories or "threat_like_phrase" in categories:
        reasons.append("high:threat_or_self_harm_term")
        return decision(HIGH, reasons, supporting, "Threat or self-harm words")

    exclusion = "social_exclusion" in categories
    context = _context_downgrade(tokens, terms)
    severe = "slur_or_extortion" in categories
    request = "pressure_request" in categories
    if context and (exclusion or severe or request) and context != "negated_or_instructional":
        # "ayaw ug duol nako" is exclusion, not self-talk; "hatagi ko sa
        # imong baon" and "palita ko og snacks" are aimed through "ko".
        context = None
    if context:
        reasons.append(f"held_low:{context}")
        if angry_tone:
            reasons.append(f"tone_ignored:{context}")
        return decision(
            LOW, reasons, supporting,
            _CONTEXT_SUMMARY.get(context, "Word not aimed at anyone"), context,
        )

    if severe:
        reasons.append("high:slur_or_extortion")
        return decision(HIGH, reasons, supporting, "Slur or extortion words")
    vulgar_floor = "vulgar_insult" in categories
    if direct_target and angry_tone:
        reasons.append("promoted_by:targeted_insult_angry_tone")
        return decision(HIGH, reasons, supporting, f"Insult aimed at someone, {angrily}")
    if direct_target and repeated:
        reasons.append("promoted_by:targeted_repetition")
        return decision(HIGH, reasons, supporting, "Insult aimed at someone, repeated")
    if exclusion:
        reasons.append("medium_floor:social_exclusion")
        if angry_tone:
            reasons.append("promoted_by:angry_tone")
        return decision(MEDIUM, reasons, supporting, SOCIAL_EXCLUSION_REASON)
    if direct_target:
        reasons.append("promoted_by:direct_target_pattern")
        if laughter_present:
            reasons.append("mocking_with_laughter")
            return decision(
                MEDIUM, reasons, supporting,
                "Insult aimed at someone, mocking with laughter",
            )
        return decision(MEDIUM, reasons, supporting, "Insult aimed at someone")
    if angry_tone:
        reasons.append("promoted_by:angry_tone")
        return decision(
            MEDIUM, reasons, supporting, f"Insult {angrily}, not aimed at anyone",
        )
    if request:
        reasons.append("medium_floor:pressure_request")
        return decision(MEDIUM, reasons, supporting, "Pushy request (copying, snacks, chores)")
    if vulgar_floor:
        reasons.append("medium_floor:vulgar_insult")
        return decision(MEDIUM, reasons, supporting, "Vulgar insult")
    if laughter_present:
        reasons.append("held_low:untargeted_with_laughter")
    reasons.append("held_low:no_aggression")
    return decision(LOW, reasons, supporting, "Monitored word, not aimed at anyone")


# Intensifiers that keep a descriptive phrase descriptive ("pangit kaayo",
# "too short", "so ugly"). Target words (ka/mo/you) are deliberately absent.
_INTENSIFIERS = frozenset({
    "kaayo", "kayo", "kaau", "kau", "jud", "gyud", "pud", "sad", "na",
    "so", "very", "too", "really", "super", "ang", "ng", "napaka", "masyado",
})


def _is_descriptive_term(term: str) -> bool:
    if term in DESCRIPTIVE_TERMS:
        return True
    tokens = term.split()
    return (
        any(token in DESCRIPTIVE_TERMS for token in tokens)
        and all(token in DESCRIPTIVE_TERMS or token in _INTENSIFIERS for token in tokens)
    )


def is_descriptive_only(monitored_terms: Iterable[object]) -> bool:
    """True when every term is a soft descriptive word (see DESCRIPTIVE_TERMS),
    optionally with an intensifier ("pangit kaayo", "too short")."""

    terms = {_normalize_term(term) for term in monitored_terms or ()} - {""}
    return bool(terms) and all(_is_descriptive_term(term) for term in terms)


def contains_high_severity_term(monitored_terms: Iterable[object]) -> bool:
    return calculate_severity(monitored_terms).level == HIGH


def contains_urgent_directive(monitored_terms: Iterable[object]) -> bool:
    normalized = {_normalize_term(term) for term in monitored_terms or ()}
    return bool(normalized & (SELF_HARM_DIRECTIVES | THREAT_LIKE_PHRASES))
