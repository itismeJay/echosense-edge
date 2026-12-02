"""Severity by how a monitored word was said: loudness (A6), playful vs real (A5).

Runs after the word-based rules (detection/severity.py + the semantic rules
in detection/fusion.py). Words still decide IF an alert happens; this only
moves the level of an alert a word already opened:

    A6 loud (clearly above the room noise floor)  insult +1 "said loudly"
    A6 soft (well below normal speech)            insult -1 "said softly"
    A5 playful: Claude banter label only (the existing >= 0.8 rule in
       fusion.apply_semantic_rules lowers it; never with angry tone + aimed).
       Laughter alone never lowers: aimed insult + laughter stays MEDIUM
       ("mocking with laughter") and gets the note "laughter heard — check
       if game or mocking".
    A5 text banter cues in the same utterance ("joke lang", "biro lang",
       char/charot/chos, lol, haha/hehe/hihi written out, "dula2 lang",
       kidding, jk): -1 "possibly a game — check", also with Haiku off.
       Not when Haiku labels it harmful (insult/threat/exclusion/shaming
       >= 0.6), nor for angry tone + aimed, nor after Haiku's banter rule
       already lowered it.
    A5 distress: the victim says stop/ayaw/tama na/hunong/undang/tigil na/
       stop it (a different utterance), crying, or another aimed insult in
       the same incident                          +1 with the reason
    Distress wins over playful (and over soft). A5 + A6 together move the
    level at most one step from the word-based level; the existing distress
    bump in fusion.apply_semantic_rules (and an aimed repeat already raised
    in calculate_severity) counts as that step. Never below LOW.

Never touched: threats, self-harm and extortion (always HIGH), uncertain/
review matches, phrases held as not aimed. Slurs keep their own rules: never
lowered and not raised by loudness (distress may still raise them). An
insult already raised by angry tone (angry AND loud) is not raised again.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re

from detection import tone_vote
from detection.llm_semantic import (
    BANTER_LABELS,
    BANTER_MIN_CONFIDENCE,
    has_victim_reaction,
)
from detection.severity import HIGH, LOW, MEDIUM, is_targeted

LOUD_REASON = "said loudly"
SOFT_REASON = "said softly"
PLAYFUL_REASON = "possibly a game — check"
LAUGHTER_NOTE = "laughter heard — check if game or mocking"
PRIOR_ANGRY_BANTER_REASON = "angry insult (AI suggested joking — check)"
REACTION_NOTE = "victim said stop"
CRYING_NOTE = "crying heard"
REPEAT_NOTE = "repeated insults in this incident"
# Reasons set by fusion.apply_semantic_rules / calculate_severity that already
# used a distress or repetition step.
PRIOR_DISTRESS_REASONS = frozenset({
    "possible victim distress", "promoted_by:targeted_repetition",
})
PRIOR_BANTER_REASON = "possible joking/banter — check context"

_STEPS = (LOW, MEDIUM, HIGH)

# Extra reaction words beyond llm_semantic.VICTIM_REACTION_PATTERN. A bare
# "ayaw" counts only as the whole utterance ("ayaw!", "ayaw na uy"): inside
# a sentence it is everyday "don't" ("ayaw ug duol nako" is exclusion).
_EXTRA_REACTION = re.compile(r"\b(?:hunong|undang|tigil na|stop it)\b", re.IGNORECASE)
_BARE_AYAW = re.compile(
    r"^\W*(?:ayaw(?:\W+(?:na|uy|oy|ba|gud|sa))*\W*)+$", re.IGNORECASE,
)


# A5 text banter cues: the speaker says it is a joke (Bisaya/Tagalog/English).
BANTER_TEXT_PATTERN = re.compile(
    r"\b(?:(?:joke|biro|dula[\s-]?(?:2|dula)?|laro)\s+(?:lang|ra|ra\s+ni|lang\s+(?:to|ni|na|uy|oy))"
    r"|joke\s+joke|char(?:ot|ing)?|chos|choz|lol|jk|j/k|(?:just\s+)?kidding|nagbibiro"
    r"|(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?)\b",
    re.IGNORECASE,
)
HARMFUL_LABELS = frozenset({"insult", "threat", "exclusion", "shaming"})
HARMFUL_MIN_CONFIDENCE = 0.6


def has_banter_text(text) -> bool:
    return bool(BANTER_TEXT_PATTERN.search(str(text or "")))


@dataclass(frozen=True, slots=True)
class ContextAdjustment:
    level: str
    reasons: tuple[str, ...] = ()
    supporting: tuple[str, ...] = ()
    summary: str = ""


def _flag(name, default=True):
    value = str(os.environ.get(name) or "").strip().lower()
    return bool(default) if not value else value in {"1", "true", "yes", "on"}


def playful_distress_enabled():
    return _flag("ECHOSENSE_PLAYFUL_DISTRESS", True)


def is_reaction(text, audio_tags=()) -> bool:
    """A listener's reaction: begging to stop, crying."""

    text = str(text or "")
    return bool(
        has_victim_reaction(text, audio_tags)
        or _EXTRA_REACTION.search(text)
        or _BARE_AYAW.match(text)
    )


def has_slur(categories) -> bool:
    return any("slur" in name and terms for name, terms in (categories or {}).items())


def _note(summary, text):
    return f"{summary}; {text}" if summary else text[:1].upper() + text[1:]


def _move(level, step):
    index = _STEPS.index(level) + step
    return _STEPS[max(0, min(len(_STEPS) - 1, index))]


def distress_signs(text_item, others, *, crying=False):
    """Reasons for A5 distress from this incident (empty: none)."""

    notes = []
    other_items = [other for other in others or () if other is not text_item]
    if any(
        getattr(other, "victim_reaction", False)
        or is_reaction(other.decision_text, getattr(other, "audio_tags", ()))
        for other in other_items
    ):
        notes.append(REACTION_NOTE)
    if crying:
        notes.append(CRYING_NOTE)
    # Only aimed repeats count; unaimed ones ("bobo ... bobo talaga") stay
    # as the word rules set them.
    if is_targeted(text_item.decision_terms, text_item.decision_text) and any(
        other.qualifies_to_open and other.decision_terms
        and not getattr(other, "victim_reaction", False)
        and not is_reaction(other.decision_text)
        and is_targeted(other.decision_terms, other.decision_text)
        for other in other_items
    ):
        notes.append(REPEAT_NOTE)
    return notes


def playful_signs(text_item):
    """Claude's banter label (>= 0.8): the only sign that may lower."""

    judgement = getattr(text_item, "llm", None)
    return bool(
        judgement is not None and judgement.ok
        and judgement.label in BANTER_LABELS
        and judgement.confidence >= BANTER_MIN_CONFIDENCE
    )


def playful_text_signs(text_item, vote=None):
    """A banter cue in the utterance's own words (works without Haiku)."""

    text = getattr(text_item, "decision_text", "") or ""
    if not has_banter_text(text):
        return False
    judgement = getattr(text_item, "llm", None)
    if (
        judgement is not None and judgement.ok
        and judgement.label in HARMFUL_LABELS
        and judgement.confidence >= HARMFUL_MIN_CONFIDENCE
    ):
        return False
    if getattr(vote, "angry_tone", False) and is_targeted(
        getattr(text_item, "decision_terms", ()), text,
    ):
        return False
    return True


def laughter_heard(vote, *, linked_laughter=False):
    return bool(linked_laughter or "yamnet" in getattr(vote, "laughter_sources", ()))


def adjust_level(
    level, *, signals, vote, categories, summary, threat=False, review=False,
    held=False, prior_reasons=(), text_item=None, others=(), crying=False,
    linked_laughter=False, thresholds=None,
):
    """Apply A6 loudness and A5 playful/distress to one word-opened utterance."""

    thresholds = thresholds or tone_vote.LoudnessThresholds.from_environment()
    supporting = []
    loudness, snr = (
        tone_vote.loudness(signals, thresholds)
        if thresholds.enabled else (tone_vote.UNKNOWN, None)
    )
    if snr is not None:
        supporting.append(f"loudness:{loudness}:{snr:.1f}db_above_floor")
    if threat or review or held:
        return ContextAdjustment(level, (), tuple(supporting), summary)
    slur = has_slur(categories)
    prior = set(prior_reasons)

    # A6 step.
    loud_step, loud_note = 0, None
    if loudness == tone_vote.LOUD and not slur:
        if getattr(vote, "angry_tone", False):
            supporting.append("loudness_already_counted_by_angry_tone")
        else:
            loud_step, loud_note = 1, LOUD_REASON
    elif loudness == tone_vote.SOFT and not slur:
        loud_step, loud_note = -1, SOFT_REASON

    # A5 step.
    distress_notes, playful, laughing = [], False, False
    prior_distress = bool(prior & PRIOR_DISTRESS_REASONS)
    if playful_distress_enabled() and text_item is not None:
        distress_notes = distress_signs(text_item, others, crying=crying)
        if not distress_notes and not prior_distress:
            playful = playful_signs(text_item)
            if not playful and playful_text_signs(text_item, vote):
                playful = True
                supporting.append("a5_banter_text")
            laughing = laughter_heard(vote, linked_laughter=linked_laughter)
        if playful:
            supporting.append("a5_playful_signs")
        if distress_notes:
            supporting.extend(f"a5_distress:{note}" for note in distress_notes)

    notes = []
    if distress_notes or prior_distress:
        # Distress wins: +1 in total (playful and soft ignored); a step the
        # existing rules already took counts as that one step.
        step = 0 if prior_distress else 1
        if step:
            notes.extend(distress_notes)
        if loud_note and loud_step > 0:
            supporting.append("loudness_capped:one_level_total")
    else:
        playful_step = -1 if (
            playful and not prior & {PRIOR_BANTER_REASON, PRIOR_ANGRY_BANTER_REASON}
        ) else 0
        step = max(-1, min(1, playful_step + loud_step))
        if step > 0:
            notes.append(loud_note)
        elif step < 0:
            if playful_step:
                notes.append(PLAYFUL_REASON)
            if loud_step < 0:
                notes.append(loud_note)
        elif playful_step and loud_step:
            supporting.append("loud_and_playful:no_change")
    if step < 0 and slur:
        step = 0
        notes = []
    new_level = _move(level, step)
    if new_level == level:
        # Already at the top/bottom: keep a playful note (still worth a check),
        # drop the others.
        notes = [note for note in notes if note == PLAYFUL_REASON]
    if laughing:
        # Laughter never moves the level; a teacher decides game or mocking.
        notes.append(LAUGHTER_NOTE)
    for note in notes:
        summary = _note(summary, note)
    return ContextAdjustment(new_level, tuple(notes), tuple(supporting), summary)
