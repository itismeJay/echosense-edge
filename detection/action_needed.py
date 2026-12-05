"""A8 "action needed" flag on a finalized alert.

Never changes IF an alert is sent or its level; it only adds a flag and a
short reason for the teacher:

    threat / self-harm / extortion words (or Claude: threat)   always
    slur at HIGH (aimed or repeated)                           "slur aimed or repeated"
    2+ HIGH alerts from this box within the window             "repeated HIGH x3 in 10 min"

needs_review alerts never get it. The flag travels in
severity_evidence.supporting_evidence ("action_needed:true",
"action_needed_reason:..."); the top-level fields are sent only with
ECHOSENSE_ALERT_ACTION_NEEDED_FIELD=true (the backend's AlertCreate is
extra="forbid" and has no such field yet).
"""

from __future__ import annotations

from collections import deque
import os
import threading

ACTION_MARKER = "action_needed:true"
ACTION_REASON_PREFIX = "action_needed_reason:"
NEEDS_REVIEW_MARKER = "needs_review:true"

_THREAT = ("threat_like_phrase", "v5_threat")
_SELF_HARM = ("self_harm_directive", "v5_self_harm")
_EXTORTION = ("extortion",)


def repeat_window_minutes(environ=None):
    env = os.environ if environ is None else environ
    try:
        value = float(str(env.get("ECHOSENSE_ACTION_REPEAT_WINDOW_MIN") or "").strip() or 10)
    except ValueError:
        value = 10.0
    return value if value > 0 else 10.0


def _has(categories, names):
    return any(categories.get(name) for name in names)


def _slur(categories):
    extortion = set(categories.get("extortion", ()))
    for name, terms in categories.items():
        if "slur" in name and set(terms) - extortion:
            return True
    return False


def category_reasons(level, categories, supporting):
    """Reasons from what was said (no history)."""

    categories = categories or {}
    supporting = set(supporting or ())
    reasons = []
    # A fuzzy-only threat guess is capped LOW for review: not a threat word.
    worded = level in ("MEDIUM", "HIGH")
    if (worded and _has(categories, _THREAT)) or (
        level == "HIGH" and "semantic_label:threat" in supporting
        and not _has(categories, _SELF_HARM + _EXTORTION)
    ):
        reasons.append("threat")
    if worded and _has(categories, _SELF_HARM):
        reasons.append("self-harm")
    if worded and _has(categories, _EXTORTION):
        reasons.append("extortion")
    if level == "HIGH" and _slur(categories):
        reasons.append("slur aimed or repeated")
    return reasons


class RepeatedHighTracker:
    """HIGH alerts from this box in the last N minutes (monotonic seconds)."""

    def __init__(self, window_minutes=None):
        self.window_seconds = 60.0 * (
            repeat_window_minutes() if window_minutes is None else float(window_minutes)
        )
        self._times = deque()
        self._lock = threading.Lock()

    @property
    def window_minutes(self):
        return self.window_seconds / 60.0

    def observe_high(self, monotonic):
        """Record one HIGH alert; return how many are in the window now."""

        with self._lock:
            self._times.append(float(monotonic))
            cutoff = float(monotonic) - self.window_seconds
            while self._times and self._times[0] < cutoff:
                self._times.popleft()
            return len(self._times)


def decide(level, categories, supporting, tracker, monotonic):
    """Return the reasons (empty: no flag). Records HIGH alerts in ``tracker``."""

    supporting = tuple(supporting or ())
    if NEEDS_REVIEW_MARKER in supporting:
        return []
    reasons = category_reasons(level, categories, supporting)
    if level == "HIGH" and tracker is not None:
        count = tracker.observe_high(monotonic)
        if count >= 2:
            reasons.append(
                f"repeated HIGH x{count} in {tracker.window_minutes:g} min"
            )
    return reasons


def evidence(reasons):
    if not reasons:
        return ()
    return (ACTION_MARKER, ACTION_REASON_PREFIX + ", ".join(reasons))


def reason_from_evidence(supporting):
    for item in supporting or ():
        if str(item).startswith(ACTION_REASON_PREFIX):
            return str(item)[len(ACTION_REASON_PREFIX):]
    return ""
