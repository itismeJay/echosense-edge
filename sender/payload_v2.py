"""Build the strict backend schema-v2 body for one finalized Edge alert."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from uuid import UUID


SCHEMA_VERSION = 2
REVIEW_MESSAGE = (
    "Unverified possible-aggression alert. Human review required."
)
TRIGGER_TYPES = frozenset({"KEYWORD", "ACOUSTIC", "TEST"})
SEVERITY_LEVELS = frozenset({"LOW", "MEDIUM", "HIGH"})
LANGUAGE_VALUES = frozenset({"fil", "ceb", "en", "mixed", "unknown"})
MATCHED_TERM_LANGUAGE_VALUES = frozenset({"fil", "ceb", "en"})

_FORBIDDEN_PRIVATE_KEYS = frozenset({
    "audio",
    "audio_base64",
    "audio_blob",
    "audio_bytes",
    "audio_data",
    "audio_debug",
    "audio_samples",
    "debug_transcript",
    "partial_transcript",
    "pcm",
    "pcm_samples",
    "raw_audio",
    "raw_pcm",
    "raw_samples",
    "raw_vosk_text",
    "recorded_audio",
    "vosk_partial",
    "wav",
    "wave_file",
    "waveform_bytes",
})
_TONE_MEASUREMENT_KEYS = (
    "rms",
    "energy_variance",
    "zero_crossing_rate",
    "peak_to_average",
)
_REQUIRED_PAYLOAD_FIELDS = frozenset({
    "event_id",
    "schema_version",
    "trigger_type",
    "severity",
    "severity_reasons",
    "review_message",
    "device_identifier",
    "event_start_timestamp",
    "event_end_timestamp",
    "severity_evidence",
    "monitored_terms",
    "monitored_word_detected",
    "detailed_acoustic_evidence",
    "transcription_status",
    "language",
    "matched_terms",
    "test_mode",
})
_OPTIONAL_PAYLOAD_FIELDS = frozenset({
    "action_needed",
    "action_needed_reason",
    "confidence",
    "direct_address_evidence",
    "language_confidence",
    "laughter_context",
    "needs_review",
    "repetition_evidence",
    "tone_evidence",
    "transcribed_text",
    "waveform_snapshot",
})
_ALLOWED_PAYLOAD_FIELDS = _REQUIRED_PAYLOAD_FIELDS | _OPTIONAL_PAYLOAD_FIELDS


class AlertPayloadValidationError(ValueError):
    """A finalized alert cannot safely satisfy the backend contract."""


def _normalized_key(value: object) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().casefold(),
    ).strip("_")


def _reject_private_content(value, *, key="") -> None:
    if _normalized_key(key) in _FORBIDDEN_PRIVATE_KEYS:
        raise AlertPayloadValidationError(
            "raw audio or debug speech fields are not allowed"
        )
    if isinstance(value, dict):
        for nested_key, nested_value in value.items():
            _reject_private_content(nested_value, key=nested_key)
    elif isinstance(value, (list, tuple)):
        for nested_value in value:
            _reject_private_content(nested_value)


def normalize_event_id(value: object) -> str:
    """Return the backend's canonical UUID string representation."""

    try:
        parsed = UUID(str(value).strip())
    except (AttributeError, TypeError, ValueError) as exc:
        raise AlertPayloadValidationError("event_id must be a valid UUID") from exc
    return str(parsed)


def _normalize_enum(value: object, allowed, field_name: str) -> str:
    normalized = str(value or "").strip().upper()
    if normalized not in allowed:
        choices = ", ".join(sorted(allowed))
        raise AlertPayloadValidationError(
            f"{field_name} must be one of: {choices}"
        )
    return normalized


def _utc_timestamp(value: object, field_name: str) -> tuple[datetime, str]:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise AlertPayloadValidationError(
                f"{field_name} must be an ISO-8601 timestamp"
            ) from exc
    else:
        raise AlertPayloadValidationError(
            f"{field_name} must be a timezone-aware timestamp"
        )
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AlertPayloadValidationError(
            f"{field_name} must include a timezone"
        )
    utc_value = parsed.astimezone(timezone.utc)
    serialized = utc_value.isoformat(timespec="microseconds").replace(
        "+00:00",
        "Z",
    )
    return utc_value, serialized


def _finite_number(
    value: object,
    field_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise AlertPayloadValidationError(f"{field_name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AlertPayloadValidationError(f"{field_name} must be numeric") from exc
    if not math.isfinite(number):
        raise AlertPayloadValidationError(f"{field_name} must be finite")
    if minimum is not None and number < minimum:
        raise AlertPayloadValidationError(f"{field_name} is below its minimum")
    if maximum is not None and number > maximum:
        raise AlertPayloadValidationError(f"{field_name} exceeds its maximum")
    return number


_MAX_LIST_ENTRIES = 50
_MAX_ENTRY_CHARS = 200
_MAX_EVIDENCE_CHARS = 16_000


def _evidence_key(text: str) -> str:
    return text.split(":", 1)[0] if ":" in text else text


def _compact_strings(cleaned: list[str], limit: int = _MAX_LIST_ENTRIES) -> list[str]:
    """Shrink a deduplicated list to ``limit`` entries without losing the alert.

    Kept first: plain flags (no ``key:value``), then the first entry of every
    distinct key, then the rest in order. The last slot becomes a summary such
    as ``omitted_evidence:12 (semantic_confidence=5, emotion=4)``.
    """
    if len(cleaned) <= limit:
        return cleaned
    flags = [i for i, text in enumerate(cleaned) if ":" not in text]
    seen_keys = set()
    first_per_key = []
    for i, text in enumerate(cleaned):
        if ":" in text and _evidence_key(text) not in seen_keys:
            seen_keys.add(_evidence_key(text))
            first_per_key.append(i)
    rest = [i for i in range(len(cleaned)) if i not in set(flags + first_per_key)]
    keep = set((flags + first_per_key + rest)[: limit - 1])
    omitted = [cleaned[i] for i in range(len(cleaned)) if i not in keep]
    counts: dict[str, int] = {}
    for text in omitted:
        counts[_evidence_key(text)] = counts.get(_evidence_key(text), 0) + 1
    detail = ", ".join(
        f"{key}={count}"
        for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    summary = f"omitted_evidence:{len(omitted)} ({detail})"
    if len(summary) > _MAX_ENTRY_CHARS:
        summary = summary[: _MAX_ENTRY_CHARS - 4] + "...)"
    return [cleaned[i] for i in sorted(keep)] + [summary]


def _bounded_strings(
    values, field_name: str, *, required=False, compact=False
) -> list[str]:
    """Clean a string list; ``compact`` summarizes instead of raising.

    Building an alert uses ``compact=True`` so a long incident is never
    dropped; validating a finished body stays strict.
    """
    cleaned = []
    for item in values or []:
        text = str(item or "").strip()
        if compact and len(text) > _MAX_ENTRY_CHARS:
            text = text[: _MAX_ENTRY_CHARS - 3] + "..."
        if not text or len(text) > _MAX_ENTRY_CHARS:
            if compact:
                continue
            raise AlertPayloadValidationError(
                f"{field_name} entries must be 1 to 200 characters"
            )
        if text not in cleaned:
            cleaned.append(text)
    if compact:
        cleaned = _compact_strings(cleaned)
    if len(cleaned) > _MAX_LIST_ENTRIES:
        raise AlertPayloadValidationError(
            f"{field_name} may contain at most 50 entries"
        )
    if required and not cleaned:
        raise AlertPayloadValidationError(f"{field_name} is required")
    return cleaned


def _severity_evidence(value, severity: str, *, compact=False) -> dict:
    if value is None:
        raise AlertPayloadValidationError("severity_evidence is required")
    if not isinstance(value, dict):
        raise AlertPayloadValidationError(
            "severity_evidence must be an object"
        )
    level = _normalize_enum(
        value.get("level"),
        SEVERITY_LEVELS,
        "severity_evidence.level",
    )
    if level != severity:
        raise AlertPayloadValidationError(
            "severity_evidence.level must match severity"
        )
    reasons = _bounded_strings(
        value.get("reasons"),
        "severity_evidence.reasons",
        required=True,
        compact=compact,
    )
    supporting = _bounded_strings(
        value.get("supporting_evidence"),
        "severity_evidence.supporting_evidence",
        compact=compact,
    )
    source_categories = value.get("term_categories") or {}
    if compact and isinstance(source_categories, dict):
        source_categories = dict(
            list(source_categories.items())[:_MAX_LIST_ENTRIES]
        )
    if not isinstance(source_categories, dict) or len(source_categories) > 50:
        raise AlertPayloadValidationError(
            "severity_evidence.term_categories must be a bounded object"
        )
    term_categories = {}
    for category, terms in source_categories.items():
        category_name = str(category or "").strip()
        if not category_name or len(category_name) > 200:
            raise AlertPayloadValidationError(
                "severity evidence category names must be 1 to 200 characters"
            )
        term_categories[category_name] = _bounded_strings(
            terms,
            f"severity_evidence.term_categories.{category_name}",
            compact=compact,
        )

    def total_characters():
        return sum(len(item) for item in reasons + supporting) + sum(
            len(category) + sum(len(term) for term in terms)
            for category, terms in term_categories.items()
        )

    if compact:
        # Shed the least important detail first: supporting entries from
        # the end (summary kept), then category term lists, never reasons.
        while total_characters() > _MAX_EVIDENCE_CHARS and len(supporting) > 1:
            supporting.pop(-2)
        while total_characters() > _MAX_EVIDENCE_CHARS and term_categories:
            term_categories.popitem()
    if total_characters() > _MAX_EVIDENCE_CHARS:
        raise AlertPayloadValidationError(
            "severity_evidence exceeds 16000 total characters"
        )
    evidence = {
        "level": level,
        "reasons": reasons,
        "term_categories": term_categories,
        "supporting_evidence": supporting,
    }
    _reject_private_content(evidence)
    return evidence


def _clean_terms(detected_words, *, compact=False) -> list[str]:
    terms = []
    for item in detected_words or []:
        term = str(item or "").strip()
        if compact and (not term or len(term) > 200):
            continue
        if not term or len(term) > 200:
            raise AlertPayloadValidationError(
                "monitored terms must be 1 to 200 characters"
            )
        if term not in terms:
            terms.append(term)
    if compact:
        terms = terms[:_MAX_LIST_ENTRIES]
    if len(terms) > 50:
        raise AlertPayloadValidationError(
            "monitored_terms may contain at most 50 entries"
        )
    return terms


def _clean_matched_terms(matched_terms, *, compact=False) -> list[dict]:
    cleaned = []
    seen = set()
    for item in matched_terms or []:
        if not isinstance(item, dict):
            raise AlertPayloadValidationError(
                "matched_terms entries must be objects"
            )
        term = str(item.get("term") or item.get("matched_text") or "").strip()
        term_id = item.get("term_id")
        if isinstance(term_id, bool) or not isinstance(term_id, int) or term_id <= 0:
            term_id = None
        if not term and term_id is None:
            raise AlertPayloadValidationError(
                "matched terms require term_id or term"
            )
        if len(term) > 100:
            raise AlertPayloadValidationError(
                "matched term text exceeds 100 characters"
            )
        language = str(item.get("language") or "").strip().lower()
        if language not in MATCHED_TERM_LANGUAGE_VALUES:
            language = None
        match_type = str(item.get("match_type") or "exact").strip().lower()
        if not match_type or len(match_type) > 30:
            raise AlertPayloadValidationError(
                "matched term match_type must be 1 to 30 characters"
            )
        identity = ("id", term_id) if term_id is not None else ("term", term.casefold())
        if identity in seen:
            continue
        evidence = {"match_type": match_type}
        if term_id is not None:
            evidence["term_id"] = term_id
        if term:
            evidence["term"] = term
        if language is not None:
            evidence["language"] = language
        cleaned.append(evidence)
        seen.add(identity)
    if compact:
        cleaned = cleaned[:_MAX_LIST_ENTRIES]
    if len(cleaned) > 50:
        raise AlertPayloadValidationError(
            "matched_terms may contain at most 50 entries"
        )
    return cleaned


def _evidence_role(value) -> str:
    role = str(value or "").strip().lower()
    if role not in {"primary_trigger", "supporting_only"}:
        raise AlertPayloadValidationError("acoustic evidence role is invalid")
    return role


def _acoustic_evidence(
    yamnet_ran,
    yamnet_class,
    yamnet_score,
    role="supporting_only",
) -> dict:
    ran = bool(yamnet_ran)
    evidence = {
        "role": _evidence_role(role),
        "yamnet": {"ran": ran},
    }
    if ran:
        label = str(yamnet_class or "").strip()
        if not label or label.casefold() == "notrun" or len(label) > 200:
            raise AlertPayloadValidationError(
                "yamnet_class must be a measured label when yamnet_ran is true"
            )
        evidence["yamnet"].update({
            "label": label,
            "score": round(
                _finite_number(
                    yamnet_score,
                    "yamnet_score",
                    minimum=0.0,
                    maximum=1.0,
                ),
                4,
            ),
        })
    return evidence


def _score(value, name):
    return round(_finite_number(value, name, minimum=0.0, maximum=1.0), 4)


def _tone_context_fields(tone_context) -> dict:
    """Speech-emotion vote values that live inside tone_evidence."""

    if tone_context is None:
        return {}
    if not isinstance(tone_context, dict):
        raise AlertPayloadValidationError("tone_context must be an object")
    fields = {}
    for key in ("emotion_score", "angry_score", "shout_score"):
        if tone_context.get(key) is not None:
            fields[key] = _score(tone_context[key], f"tone_context.{key}")
    if tone_context.get("rms_ratio") is not None:
        fields["speech_loudness_ratio"] = round(
            _finite_number(tone_context["rms_ratio"], "tone_context.rms_ratio", minimum=0.0),
            3,
        )
    if "angry_tone" in tone_context:
        fields["angry_tone"] = bool(tone_context["angry_tone"])
    reason = str(tone_context.get("reason") or "").strip()
    if reason:
        if len(reason) > 300:
            raise AlertPayloadValidationError("tone reason exceeds 300 characters")
        fields["reason"] = reason
    return fields


def _laughter_context(tone_context, marker_present) -> dict | None:
    laughter = (tone_context or {}).get("laughter") if isinstance(tone_context, dict) else None
    laughter = laughter if isinstance(laughter, dict) else {}
    if not (marker_present or laughter.get("detected")):
        return None
    context = {"detected": True}
    if laughter.get("score") is not None:
        context["score"] = _score(laughter["score"], "laughter.score")
    sources = [str(item)[:40] for item in laughter.get("sources") or ()][:5]
    if sources:
        context["sources"] = sources
    if "mocking" in laughter:
        context["mocking"] = bool(laughter["mocking"])
    return context


def _tone_evidence(
    emotion,
    tone_data,
    role="supporting_only",
    tone_context=None,
) -> dict | None:
    measurements = {}
    source = tone_data or {}
    if not isinstance(source, dict):
        raise AlertPayloadValidationError("tone_data must be an object")
    for key in _TONE_MEASUREMENT_KEYS:
        if key in source and source[key] is not None:
            measurements[key] = round(
                _finite_number(source[key], f"tone_data.{key}"),
                4,
            )
    label = str(emotion or "").strip()
    context = _tone_context_fields(tone_context)
    if not measurements and not context and label.casefold() in {"", "unknown"}:
        return None
    evidence = {"role": _evidence_role(role)}
    evidence.update(context)
    if label and label.casefold() != "unknown":
        if len(label) > 100:
            raise AlertPayloadValidationError("emotion exceeds 100 characters")
        evidence["emotion"] = label
    if measurements:
        evidence["measurements"] = measurements
    return evidence


def _clean_waveform(values) -> list[int]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        raise AlertPayloadValidationError(
            "waveform_snapshot must be a sparse numeric list"
        )
    if len(values) > 256:
        raise AlertPayloadValidationError(
            "waveform_snapshot may contain at most 256 points"
        )
    cleaned = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise AlertPayloadValidationError(
                "waveform_snapshot points must be integers"
            )
        if not 0 <= value <= 32768:
            raise AlertPayloadValidationError(
                "waveform_snapshot points must be between 0 and 32768"
            )
        cleaned.append(value)
    return cleaned


def build_alert_payload_v2(
    *,
    event_id,
    trigger_type,
    severity,
    event_start_timestamp,
    event_end_timestamp,
    device_identifier,
    transcribed_text="",
    detected_words=None,
    confidence=None,
    language="unknown",
    language_confidence=None,
    matched_terms=None,
    severity_evidence=None,
    yamnet_class="NotRun",
    yamnet_score=0.0,
    yamnet_ran=False,
    emotion="unknown",
    tone_data=None,
    waveform_snapshot=None,
    acoustic_evidence_role="supporting_only",
    test_mode=False,
    tone_context=None,
) -> dict:
    """Return one deterministic, backend-compatible schema-v2 body.

    ``tone_context`` (speech-emotion vote: emotion_score, angry_score,
    angry_tone, shout_score, rms_ratio, reason, laughter{detected, score,
    sources, mocking}) is written inside the existing ``tone_evidence`` and
    ``laughter_context`` fields; no new top-level field is added.
    """

    canonical_event_id = normalize_event_id(event_id)
    normalized_trigger = _normalize_enum(
        trigger_type,
        TRIGGER_TYPES,
        "trigger_type",
    )
    normalized_test_mode = bool(test_mode)
    if normalized_trigger == "TEST" and not normalized_test_mode:
        raise AlertPayloadValidationError(
            "TEST trigger_type requires test_mode=true"
        )
    if normalized_trigger != "TEST" and normalized_test_mode:
        raise AlertPayloadValidationError(
            "test_mode=true requires trigger_type=TEST"
        )
    normalized_severity = _normalize_enum(
        severity,
        SEVERITY_LEVELS,
        "severity",
    )
    device_id = str(device_identifier or "").strip()
    if not device_id or len(device_id) > 100:
        raise AlertPayloadValidationError(
            "device_identifier must be 1 to 100 characters"
        )
    started_at, serialized_start = _utc_timestamp(
        event_start_timestamp,
        "event_start_timestamp",
    )
    ended_at, serialized_end = _utc_timestamp(
        event_end_timestamp,
        "event_end_timestamp",
    )
    if ended_at < started_at:
        raise AlertPayloadValidationError(
            "event_end_timestamp must not precede event_start_timestamp"
        )

    monitored_terms = _clean_terms(detected_words, compact=True)
    evidence = _severity_evidence(
        severity_evidence,
        normalized_severity,
        compact=True,
    )
    payload = {
        "event_id": canonical_event_id,
        "schema_version": SCHEMA_VERSION,
        "trigger_type": normalized_trigger,
        "severity": normalized_severity,
        "severity_reasons": list(evidence["reasons"]),
        "review_message": REVIEW_MESSAGE,
        "device_identifier": device_id,
        "event_start_timestamp": serialized_start,
        "event_end_timestamp": serialized_end,
        "severity_evidence": evidence,
        "monitored_terms": monitored_terms,
        "monitored_word_detected": bool(monitored_terms),
        "detailed_acoustic_evidence": _acoustic_evidence(
            yamnet_ran,
            yamnet_class,
            yamnet_score,
            acoustic_evidence_role,
        ),
        "transcription_status": (
            "complete" if str(transcribed_text or "").strip() else "unavailable"
        ),
        "language": str(language or "unknown").strip().lower(),
        "matched_terms": _clean_matched_terms(matched_terms, compact=True),
        "test_mode": normalized_test_mode,
    }
    if payload["language"] not in LANGUAGE_VALUES:
        raise AlertPayloadValidationError(
            "language must be fil, ceb, en, mixed, or unknown"
        )
    transcript = str(transcribed_text or "")
    if len(transcript) > 10_000:
        raise AlertPayloadValidationError(
            "transcribed_text exceeds 10000 characters"
        )
    if transcript:
        payload["transcribed_text"] = transcript
    if confidence is not None:
        payload["confidence"] = round(
            _finite_number(
                confidence,
                "confidence",
                minimum=0.0,
                maximum=1.0,
            ),
            4,
        )
    if language_confidence is not None:
        payload["language_confidence"] = round(
            _finite_number(
                language_confidence,
                "language_confidence",
                minimum=0.0,
                maximum=1.0,
            ),
            4,
        )
    tone_evidence = _tone_evidence(
        emotion,
        tone_data,
        acoustic_evidence_role,
        tone_context,
    )
    if tone_evidence is not None:
        payload["tone_evidence"] = tone_evidence
    supporting = set(evidence["supporting_evidence"])
    if "repeated_monitored_evidence" in supporting:
        payload["repetition_evidence"] = {"detected": True}
    if "direct_target_pattern" in supporting:
        payload["direct_address_evidence"] = {"detected": True}
    # Uncertain alert: dashboard only, no push. Always flagged inside
    # severity_evidence.supporting_evidence ("needs_review:true"); the
    # top-level field is sent only once the backend accepts it
    # (AlertCreate is extra="forbid": ECHOSENSE_ALERT_NEEDS_REVIEW_FIELD=true).
    if "needs_review:true" in supporting and _env_flag("ECHOSENSE_ALERT_NEEDS_REVIEW_FIELD"):
        payload["needs_review"] = True
    # A8 action needed: always in supporting_evidence ("action_needed:true",
    # "action_needed_reason:..."); top-level fields only once the backend
    # accepts them (ECHOSENSE_ALERT_ACTION_NEEDED_FIELD=true). Never on a
    # needs_review alert.
    if (
        "action_needed:true" in supporting
        and "needs_review:true" not in supporting
        and _env_flag("ECHOSENSE_ALERT_ACTION_NEEDED_FIELD")
    ):
        payload["action_needed"] = True
        reason = next(
            (item.split(":", 1)[1] for item in evidence["supporting_evidence"]
             if item.startswith("action_needed_reason:")),
            "",
        )
        if reason:
            payload["action_needed_reason"] = reason[:200]
    laughter_context = _laughter_context(
        tone_context,
        bool(supporting & {
            "laughter_or_excitement_marker_present",
            "acoustic_laughter_observed",
            "laughter_context",
        }),
    )
    if laughter_context is not None:
        payload["laughter_context"] = laughter_context
    waveform = _clean_waveform(waveform_snapshot)
    if waveform:
        payload["waveform_snapshot"] = waveform

    _reject_private_content(payload)
    validate_alert_payload_v2(payload)
    return payload


def _env_flag(name):
    import os
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def validate_alert_payload_v2(payload: object) -> None:
    """Fail closed unless a body matches the Edge's locked schema-v2 subset."""

    if not isinstance(payload, dict):
        raise AlertPayloadValidationError("alert payload must be an object")
    missing = _REQUIRED_PAYLOAD_FIELDS - payload.keys()
    unexpected = payload.keys() - _ALLOWED_PAYLOAD_FIELDS
    if missing:
        raise AlertPayloadValidationError("schema-v2 payload is incomplete")
    if unexpected:
        raise AlertPayloadValidationError(
            "schema-v2 payload contains unsupported fields"
        )
    if (
        isinstance(payload.get("schema_version"), bool)
        or payload.get("schema_version") != 2
    ):
        raise AlertPayloadValidationError("schema_version must be integer 2")
    if normalize_event_id(payload.get("event_id")) != payload.get("event_id"):
        raise AlertPayloadValidationError("event_id must use canonical UUID form")
    if payload.get("trigger_type") not in TRIGGER_TYPES:
        raise AlertPayloadValidationError("trigger_type is invalid")
    if payload.get("severity") not in SEVERITY_LEVELS:
        raise AlertPayloadValidationError("severity must be uppercase")
    if payload.get("review_message") != REVIEW_MESSAGE:
        raise AlertPayloadValidationError("review_message is invalid")
    device_id = payload.get("device_identifier")
    if not isinstance(device_id, str) or not device_id.strip() or len(device_id) > 100:
        raise AlertPayloadValidationError("device_identifier is invalid")
    started_at, _serialized_start = _utc_timestamp(
        payload.get("event_start_timestamp"),
        "event_start_timestamp",
    )
    ended_at, _serialized_end = _utc_timestamp(
        payload.get("event_end_timestamp"),
        "event_end_timestamp",
    )
    if ended_at < started_at:
        raise AlertPayloadValidationError(
            "event_end_timestamp must not precede event_start_timestamp"
        )
    if payload.get("trigger_type") == "TEST":
        if payload.get("test_mode") is not True:
            raise AlertPayloadValidationError(
                "TEST trigger_type requires test_mode=true"
            )
    elif payload.get("test_mode") is not False:
        raise AlertPayloadValidationError(
            "test_mode=true requires trigger_type=TEST"
        )
    severity_reasons = _bounded_strings(
        payload.get("severity_reasons"),
        "severity_reasons",
        required=True,
    )
    evidence = _severity_evidence(
        payload.get("severity_evidence"),
        payload["severity"],
    )
    if severity_reasons != evidence["reasons"]:
        raise AlertPayloadValidationError(
            "severity_reasons must match severity_evidence.reasons"
        )
    if payload.get("transcription_status") == "complete" and not str(
        payload.get("transcribed_text") or ""
    ).strip():
        raise AlertPayloadValidationError(
            "complete transcription requires transcribed_text"
        )
    if payload.get("language") not in LANGUAGE_VALUES:
        raise AlertPayloadValidationError("language is invalid")
    _reject_private_content(payload)
