"""Severity by how a monitored word was said (A6 loudness).

Runs after the word-based rules (detection/severity.py + the semantic rules
in detection/fusion.py). Words still decide IF an alert happens; this only
moves the level of an alert a word already opened:

    loud (clearly above the room noise floor)   insult +1 "said loudly"
    soft (well below normal speech)             insult -1 "said softly", min LOW
    normal / unknown                            no change

Never touched: threats, self-harm and extortion (always HIGH), slurs (their
own rules), uncertain/review matches, phrases held as not aimed. An insult
already raised by angry tone (angry AND loud) is not raised again.
"""

from __future__ import annotations

from dataclasses import dataclass

from detection import tone_vote
from detection.severity import HIGH, LOW, MEDIUM

LOUD_REASON = "said loudly"
SOFT_REASON = "said softly"

_UP = {LOW: MEDIUM, MEDIUM: HIGH, HIGH: HIGH}
_DOWN = {HIGH: MEDIUM, MEDIUM: LOW, LOW: LOW}


@dataclass(frozen=True, slots=True)
class ContextAdjustment:
    level: str
    reasons: tuple[str, ...] = ()
    supporting: tuple[str, ...] = ()
    summary: str = ""


def has_slur(categories) -> bool:
    return any("slur" in name and terms for name, terms in (categories or {}).items())


def _note(summary, text):
    return f"{summary}; {text}" if summary else text[:1].upper() + text[1:]


def adjust_level(
    level, *, signals, vote, categories, summary, threat=False, review=False,
    held=False, thresholds=None,
):
    """Apply the A6 loudness step to one word-opened utterance."""

    thresholds = thresholds or tone_vote.LoudnessThresholds.from_environment()
    supporting = []
    if not thresholds.enabled:
        return ContextAdjustment(level, (), (), summary)
    loudness, snr = tone_vote.loudness(signals, thresholds)
    if snr is not None:
        supporting.append(f"loudness:{loudness}:{snr:.1f}db_above_floor")
    if threat or review or held or has_slur(categories):
        return ContextAdjustment(level, (), tuple(supporting), summary)
    reasons = []
    if loudness == tone_vote.LOUD:
        if getattr(vote, "angry_tone", False):
            # Angry tone already needs a loud cue and already raised it.
            supporting.append("loudness_already_counted_by_angry_tone")
        elif level != HIGH:
            level = _UP[level]
            reasons.append(LOUD_REASON)
            summary = _note(summary, LOUD_REASON)
    elif loudness == tone_vote.SOFT and level != LOW:
        level = _DOWN[level]
        reasons.append(SOFT_REASON)
        summary = _note(summary, SOFT_REASON)
    return ContextAdjustment(level, tuple(reasons), tuple(supporting), summary)
