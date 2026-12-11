"""Thread-safe single-incident coordinator for independent detector evidence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import queue
import threading
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from audio.shared_source import AudioFrame, RollingAudioBuffer
from audio.waveform import get_waveform_snapshot_float32
from config import DetectionRuntimeConfig
from detection import action_needed
from detection.evidence import (
    AcousticEvidence,
    AlertUpdate,
    FinalizedIncident,
    TextEvidence,
)
from detection.fusion import (
    fuse_event_evidence,
    is_time_linked,
    linked_acoustic,
    strong_acoustic,
)
from detection.severity import SEVERITY_ORDER, contains_urgent_directive


@dataclass(slots=True)
class ActiveIncident:
    event_id: str
    trigger_type: str
    triggered_at: datetime
    trigger_monotonic: float
    close_deadline: float
    hard_deadline: float
    text_evidence: deque
    acoustic_evidence: deque
    audio_context: RollingAudioBuffer
    opener: str
    evidence_overflow_count: int = 0
    non_qualifying_text_count: int = 0
    last_audio_sequence: int | None = None
    # Threat fast lane: close at the deadline without waiting for pending
    # utterances (their Claude calls) that arrived earlier.
    urgent: bool = False
    # Early alert: what was already sent for this event (alert + updates).
    emitted: bool = False
    sent_level: str = "LOW"
    sent_terms: tuple = ()
    sent_count: int = 0
    update_seq: int = 0
    # A8: this incident's HIGH is counted once in the repeated-HIGH tracker.
    high_observed: bool = False
    repeat_reasons: tuple = ()


@dataclass(frozen=True, slots=True)
class ClosedTextIncident:
    event_id: str
    closed_monotonic: float
    terms: frozenset
    severity: str
    duplicates: list = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CoordinatorSubmission:
    event_id: str | None
    opened: bool = False
    joined: bool = False
    # Event id of the closed incident this text was logged against as a
    # duplicate (same terms, same-or-lower severity, inside the window).
    duplicate_of: str | None = None
    finalized: tuple[FinalizedIncident, ...] = ()


class EventCoordinator:
    """Own zero or one incident and finalize exactly once into one callback."""

    def __init__(
        self,
        *,
        config: DetectionRuntimeConfig | None = None,
        pre_trigger_buffer: RollingAudioBuffer | None = None,
        finalizer=None,
        monotonic_clock=time.monotonic,
        wall_clock=lambda: datetime.now(timezone.utc),
        event_id_factory=lambda: str(uuid4()),
    ):
        self.config = config or DetectionRuntimeConfig()
        self.pre_trigger_buffer = pre_trigger_buffer
        self.finalizer = finalizer
        self._monotonic_clock = monotonic_clock
        self._wall_clock = wall_clock
        self._event_id_factory = event_id_factory
        self._lock = threading.RLock()
        self._active = None
        # Most recently closed incident that carried text evidence. Only the
        # duplicate guard reads it; nothing is ever cooldown-suppressed.
        self._last_text_incident = None
        # Recent acoustic windows, so a transcript that arrives after Whisper
        # finishes can still be linked to the sound of the moment it was said.
        self._recent_acoustic = deque(maxlen=self.config.evidence_history_size)
        self._finalized_count = 0
        self._duplicate_count = 0
        self._acoustic_only_burst = False
        self._closed = False
        # Arrival times of utterances whose evidence is still being built
        # (waiting for Claude). An incident whose window they arrived in
        # stays open until they are submitted (capped by the hard maximum).
        self._pending_arrivals = []
        # Recent reaction utterances ("tama na", "stop", crying) that open
        # nothing; fusion reads them as the victim's reaction in an incident.
        self._recent_reactions = deque(maxlen=self.config.evidence_history_size)
        # A8: HIGH alerts from this box, for "repeated HIGH" action_needed.
        self._action_tracker = action_needed.RepeatedHighTracker()
        # Set on every state change so the runtime's close timer re-plans.
        self._wake = threading.Event()

    @property
    def active_incident(self):
        with self._lock:
            return self._active

    @property
    def finalized_count(self):
        with self._lock:
            return self._finalized_count

    @property
    def duplicate_count(self):
        with self._lock:
            return self._duplicate_count

    @property
    def last_text_incident(self):
        with self._lock:
            return self._last_text_incident

    def _duplicate_of(self, evidence, evidence_time):
        """Return the closed text incident this text merely repeats, if any.

        Duplicate only when every term was already in that incident, the
        severity is not higher, and it is inside the duplicate window.
        Acoustic evidence and acoustic-only incidents never take part.
        """

        window = self.config.duplicate_window_seconds
        last = self._last_text_incident
        if window <= 0 or last is None or not isinstance(evidence, TextEvidence):
            return None
        terms = frozenset(evidence.decision_terms)
        if not terms or not terms <= last.terms:
            return None
        if evidence_time - last.closed_monotonic >= window:
            return None
        # Judge severity as this text would be fused on its own, so a repeat
        # that is now shouted (acoustically promoted) is a new incident.
        severity = fuse_event_evidence(
            (evidence,),
            tuple(linked_acoustic(
                (evidence,),
                tuple(self._recent_acoustic),
                self.config.corroboration_window_seconds,
            )),
            duration_seconds=0.0,
            config=self.config,
        ).level
        if SEVERITY_ORDER[severity] > SEVERITY_ORDER[last.severity]:
            return None
        return last

    def high_whatever_claude_says(self, variants):
        """True when the evidence is delivered as HIGH under every variant.

        ``variants`` is one text evidence with each answer Claude could give
        (TextDetector.early_variants). Fused like the incident it would join
        (or open), with the acoustic windows it would link to. HIGH is the
        top level, so a later answer could not change the alert.
        """

        window = self.config.corroboration_window_seconds
        with self._lock:
            active = self._active
            texts = tuple(active.text_evidence) if active is not None else ()
            acoustic = tuple(self._recent_acoustic)
            if active is not None:
                acoustic = tuple({
                    self._acoustic_identity(item): item
                    for item in tuple(active.acoustic_evidence) + acoustic
                }.values())
        for variant in variants:
            items = texts + (variant,)
            fusion = fuse_event_evidence(
                items,
                tuple(linked_acoustic(items, acoustic, window)),
                duration_seconds=0.0,
                config=self.config,
            )
            if not fusion.deliver or fusion.level != "HIGH":
                return False
        return bool(variants)

    def _new_active(self, trigger_type, wall_time, mono_time):
        event_id = self._event_id_factory()
        hard_deadline = mono_time + self.config.max_event_seconds
        close_deadline = min(
            hard_deadline,
            mono_time + self.config.post_trigger_seconds,
        )
        audio_context = RollingAudioBuffer(
            self.config.pre_trigger_seconds + self.config.max_event_seconds,
        )
        if self.pre_trigger_buffer is not None:
            audio_context.seed(
                self.pre_trigger_buffer.snapshot(
                    self.config.pre_trigger_seconds
                )
            )
        active = ActiveIncident(
            event_id=event_id,
            trigger_type=trigger_type,
            triggered_at=wall_time.astimezone(timezone.utc),
            trigger_monotonic=mono_time,
            close_deadline=close_deadline,
            hard_deadline=hard_deadline,
            text_evidence=deque(maxlen=self.config.evidence_history_size),
            acoustic_evidence=deque(maxlen=self.config.evidence_history_size),
            audio_context=audio_context,
            opener="TEXT" if trigger_type == "KEYWORD" else "ACOUSTIC",
        )
        self._active = active
        print(
            f"[INCIDENT] opened event={event_id} opener={active.opener} "
            f"close_in={close_deadline - mono_time:.3f}s"
        )
        return active

    def _extend(self, active, evidence_time):
        previous = active.close_deadline
        active.close_deadline = min(
            active.hard_deadline,
            max(
                active.close_deadline,
                evidence_time + self.config.event_extension_seconds,
            ),
        )
        if active.close_deadline > previous:
            print(
                f"[INCIDENT] extended event={active.event_id} "
                f"deadline={active.close_deadline:.6f}"
            )

    @staticmethod
    def _text_identity(evidence):
        return (
            evidence.observed_monotonic,
            evidence.transcript,
            evidence.detected_terms,
        )

    @staticmethod
    def _acoustic_identity(evidence):
        return (
            evidence.monotonic_start,
            evidence.monotonic_end,
            evidence.yamnet_label,
            evidence.yamnet_score,
            evidence.tone_aggressive,
        )

    def _append_bounded(self, active, collection, evidence, identity):
        if any(identity(existing) == identity(evidence) for existing in collection):
            return False
        full = len(collection) == collection.maxlen
        collection.append(evidence)
        if full:
            active.evidence_overflow_count += 1
            print(
                f"[INCIDENT] event={active.event_id} "
                f"evidence_overflow_count={active.evidence_overflow_count} "
                "policy=drop_oldest"
            )
        return True

    def _submit(self, evidence, trigger_type, evidence_time, wall_time, *, arrival=None):
        dispatch = []
        with self._lock:
            if self._closed:
                if arrival is not None:
                    self._resolve_arrival(arrival)
                raise RuntimeError("coordinator is shut down")
            effective_now = max(self._monotonic_clock(), evidence_time)
            dispatch.extend(self._finalize_due_locked(effective_now))
            if arrival is not None:
                self._resolve_arrival(arrival)
            active = self._active
            qualifying = evidence.qualifies_to_open
            if active is None:
                duplicate_of = (
                    self._duplicate_of(evidence, evidence_time)
                    if qualifying
                    else None
                )
                if isinstance(evidence, AcousticEvidence):
                    # Sound never opens an incident or alert by itself. It is
                    # kept in _recent_acoustic so a transcript can link to it.
                    if qualifying and not self._acoustic_only_burst:
                        print(
                            "[ACOUSTIC_ONLY] aggressive_sound=true "
                            "incident=false sent=false"
                        )
                    self._acoustic_only_burst = qualifying
                    result = CoordinatorSubmission(None, finalized=tuple(dispatch))
                elif not qualifying:
                    result = CoordinatorSubmission(None, finalized=tuple(dispatch))
                elif duplicate_of is not None:
                    self._duplicate_count += 1
                    age = evidence_time - duplicate_of.closed_monotonic
                    if len(duplicate_of.duplicates) < self.config.evidence_history_size:
                        duplicate_of.duplicates.append(evidence)
                    print(
                        f"[INCIDENT] duplicate_of={duplicate_of.event_id} "
                        f"terms={','.join(sorted(evidence.detected_terms))} "
                        f"severity={evidence.baseline_severity} "
                        f"seconds_after_close={age:.1f} "
                        f"duplicates={len(duplicate_of.duplicates)} alert=false"
                    )
                    result = CoordinatorSubmission(
                        None,
                        duplicate_of=duplicate_of.event_id,
                        finalized=tuple(dispatch),
                    )
                else:
                    active = self._new_active(trigger_type, wall_time, evidence_time)
                    self._attach(active, evidence)
                    self._after_attach(active, evidence, evidence_time)
                    dispatch.extend(self._emit_locked(active, effective_now))
                    dispatch.extend(
                        self._finalize_due_locked(effective_now)
                    )
                    result = CoordinatorSubmission(
                        active.event_id,
                        opened=True,
                        finalized=tuple(dispatch),
                    )
            else:
                # Exact timestamp ties prefer text. This is the only case where
                # opener normalization occurs; later evidence never rewrites it.
                if (
                    evidence_time == active.trigger_monotonic
                    and trigger_type == "KEYWORD"
                    and active.trigger_type == "ACOUSTIC"
                ):
                    active.trigger_type = "KEYWORD"
                    active.opener = "TEXT"
                joined = self._attach(active, evidence)
                if joined and self._extends_incident(active, evidence):
                    self._extend(active, evidence_time)
                self._after_attach(active, evidence, evidence_time)
                if joined and isinstance(evidence, TextEvidence):
                    dispatch.extend(self._emit_locked(active, effective_now))
                dispatch.extend(
                    self._finalize_due_locked(effective_now)
                )
                result = CoordinatorSubmission(
                    active.event_id,
                    joined=joined,
                    finalized=tuple(dispatch),
                )
            self._wake.set()
        self._dispatch(dispatch)
        return result

    def _extends_incident(self, active, evidence):
        """Only text, or strong acoustic time-linked to that text, extends.

        Ordinary acoustic windows are recorded but never keep an incident
        open; a loud classroom would otherwise hold every incident open until
        max_event_seconds.
        """

        if not evidence.qualifies_to_open:
            return False
        if isinstance(evidence, TextEvidence):
            return True
        window = self.config.corroboration_window_seconds
        texts = tuple(active.text_evidence)
        if not any(is_time_linked(text, evidence, window) for text in texts):
            return False
        return strong_acoustic(
            linked_acoustic(texts, tuple(active.acoustic_evidence), window),
            self.config,
        )

    def _after_attach(self, active, evidence, evidence_time):
        if isinstance(evidence, AcousticEvidence):
            return
        if not evidence.qualifies_to_open:
            return
        window = self.config.corroboration_window_seconds
        for recent in tuple(self._recent_acoustic):
            if is_time_linked(evidence, recent, window):
                self._append_bounded(
                    active,
                    active.acoustic_evidence,
                    recent,
                    self._acoustic_identity,
                )
        if contains_urgent_directive(evidence.decision_terms):
            # Threat-like and self-harm phrases are sent without waiting for
            # the incident window to close.
            active.close_deadline = min(active.close_deadline, evidence_time)
            active.urgent = True
            print(
                f"[INCIDENT] urgent_term=true event={active.event_id} "
                "finalize=immediate"
            )

    def _attach(self, active, evidence):
        if isinstance(evidence, TextEvidence):
            if not evidence.qualifies_to_open:
                # Normal classroom words are not incident content. Retain only
                # a bounded activity count; never retain their transcript.
                active.non_qualifying_text_count = min(
                    active.non_qualifying_text_count + 1,
                    self.config.evidence_history_size,
                )
                return False
            return self._append_bounded(
                active,
                active.text_evidence,
                evidence,
                self._text_identity,
            )
        return self._append_bounded(
            active,
            active.acoustic_evidence,
            evidence,
            self._acoustic_identity,
        )

    def note_text_arrival(self, observed_monotonic, reaction=None):
        """An utterance arrived; its evidence follows once Claude answers.

        The incident window counts from arrival, not from Claude's answer:
        an incident does not close before the evidence of an utterance that
        arrived inside its window is submitted (``submit_text`` with the same
        ``observed_monotonic``), capped by the hard maximum. ``reaction``: the
        utterance's lexicon-only evidence when it is a victim reaction that
        opens nothing, recorded at once without waiting for Claude.
        """

        with self._lock:
            self._pending_arrivals.append(float(observed_monotonic))
            if reaction is not None:
                self._remember_reaction(reaction)
            self._wake.set()

    def _remember_reaction(self, evidence):
        if evidence.qualifies_to_open or not getattr(evidence, "victim_reaction", False):
            return
        if any(
            item.observed_monotonic == evidence.observed_monotonic
            for item in self._recent_reactions
        ):
            return
        self._recent_reactions.append(evidence)

    def _resolve_arrival(self, observed_monotonic):
        try:
            self._pending_arrivals.remove(float(observed_monotonic))
        except ValueError:
            pass

    def submit_text(self, evidence: TextEvidence):
        if not isinstance(evidence, TextEvidence):
            raise TypeError("submit_text requires TextEvidence")
        with self._lock:
            self._remember_reaction(evidence)
        # The arrival stays pending until the evidence is attached, so an
        # incident it arrived inside cannot close just before it joins.
        return self._submit(
            evidence,
            "KEYWORD",
            evidence.observed_monotonic,
            evidence.observed_at,
            arrival=evidence.observed_monotonic,
        )

    def submit_acoustic(self, evidence: AcousticEvidence):
        if not isinstance(evidence, AcousticEvidence):
            raise TypeError("submit_acoustic requires AcousticEvidence")
        with self._lock:
            self._recent_acoustic.append(evidence)
        return self._submit(
            evidence,
            "ACOUSTIC",
            evidence.monotonic_end,
            evidence.interval_ended_at,
        )

    def observe_audio(self, frame: AudioFrame):
        with self._lock:
            active = self._active
            if active is None or frame.monotonic_end < active.trigger_monotonic:
                return False
            if active.last_audio_sequence == frame.sequence:
                return False
            active.audio_context.append(frame)
            active.last_audio_sequence = frame.sequence
            return True

    def _finalize_due_locked(self, now):
        active = self._active
        if active is None or now < min(active.close_deadline, active.hard_deadline):
            return []
        if (
            not active.urgent
            and now < active.hard_deadline
            and self._waiting_for_arrival(active, now)
        ):
            return []
        deadline = min(active.close_deadline, active.hard_deadline)
        # Closing after the window (Claude was slow): a reaction said until
        # now still counts.
        finalized = self._finalize_locked(
            deadline, reactions_until=min(max(now, deadline), active.hard_deadline),
        )
        return [finalized] if finalized is not None else []

    def _waiting_for_arrival(self, active, now):
        # Stale entries (evidence never submitted) cannot hold anything open.
        horizon = now - 2 * self.config.max_event_seconds
        self._pending_arrivals = [t for t in self._pending_arrivals if t >= horizon]
        return any(t <= active.close_deadline for t in self._pending_arrivals)

    def _reactions_for(self, active, final_monotonic):
        own = {item.observed_monotonic for item in active.text_evidence}
        return tuple(
            item for item in self._recent_reactions
            if active.trigger_monotonic <= item.observed_monotonic <= final_monotonic
            and item.observed_monotonic not in own
        )

    def _action_reasons(self, active, fusion, final_monotonic):
        """A8 reasons; an incident's HIGH counts once in the repeat tracker."""

        record = fusion.level == "HIGH" and not active.high_observed
        reasons = action_needed.decide(
            fusion.level, fusion.term_categories, fusion.supporting_evidence,
            self._action_tracker if record else None, final_monotonic,
        )
        if record and action_needed.NEEDS_REVIEW_MARKER not in tuple(
            fusion.supporting_evidence
        ):
            active.high_observed = True
            active.repeat_reasons = tuple(
                r for r in reasons if r.startswith("repeated HIGH")
            )
        elif fusion.level == "HIGH" and active.repeat_reasons and (
            action_needed.NEEDS_REVIEW_MARKER not in tuple(fusion.supporting_evidence)
        ):
            reasons = list(dict.fromkeys(list(reasons) + list(active.repeat_reasons)))
        return reasons

    def _build_locked(self, active, final_monotonic, *, reactions_until=None, keep_audio):
        """Fuse the incident as it stands. Returns (incident or None, fusion)."""

        duration = max(0.0, final_monotonic - active.trigger_monotonic)
        reactions = self._reactions_for(
            active, final_monotonic if reactions_until is None else reactions_until,
        )
        fusion = fuse_event_evidence(
            tuple(active.text_evidence) + reactions,
            tuple(active.acoustic_evidence),
            duration_seconds=duration,
            config=self.config,
        )
        if not fusion.deliver:
            return None, fusion
        action_reasons = self._action_reasons(active, fusion, final_monotonic)
        # Markers first so an over-long evidence list never summarizes them away.
        supporting_evidence = tuple(dict.fromkeys(
            action_needed.evidence(action_reasons) + tuple(fusion.supporting_evidence)
        ))
        if action_reasons:
            print(
                f"[ACTION_NEEDED] event={active.event_id} severity={fusion.level} "
                f"reason=\"{', '.join(action_reasons)}\""
            )
        pcm = active.audio_context.snapshot()
        waveform = (
            tuple(get_waveform_snapshot_float32(
                pcm,
                num_points=self.config.waveform_points,
            ))
            if pcm.size
            else ()
        )
        pcm = None
        if not keep_audio:
            active.audio_context.clear()
        incident = FinalizedIncident(
            event_id=active.event_id,
            trigger_type=active.trigger_type,
            triggered_at=active.triggered_at,
            finalized_at=active.triggered_at + timedelta(seconds=duration),
            duration_seconds=duration,
            text_evidence=tuple(active.text_evidence),
            acoustic_evidence=tuple(active.acoustic_evidence),
            severity=fusion.level,
            severity_reasons=fusion.reasons,
            term_categories=fusion.term_categories,
            supporting_evidence=supporting_evidence,
            confidence=fusion.confidence,
            waveform_snapshot=waveform,
            summary=fusion.summary,
            tone=fusion.tone,
        )
        return incident, fusion

    @staticmethod
    def _incident_terms(incident):
        return tuple(dict.fromkeys(
            term
            for item in incident.text_evidence
            if item.qualifies_to_open
            for term in item.decision_terms
        ))

    @staticmethod
    def _qualifying_count(incident):
        return sum(1 for item in incident.text_evidence if item.qualifies_to_open)

    def _emit_locked(self, active, now):
        """Early alert: send the first decided hit now, later hits as updates."""

        if not self.config.early_alert:
            return []
        if not any(item.qualifies_to_open for item in active.text_evidence):
            return []
        final_time = min(max(now, active.trigger_monotonic), active.hard_deadline)
        incident, _ = self._build_locked(
            active, final_time, reactions_until=final_time, keep_audio=True,
        )
        if incident is None:
            return []
        if not active.emitted:
            active.emitted = True
            active.sent_level = incident.severity
            active.sent_terms = self._incident_terms(incident)
            active.sent_count = self._qualifying_count(incident)
            print(
                f"[INCIDENT] early_alert event={incident.event_id} "
                f"severity={incident.severity} incident_open=true"
            )
            return [incident]
        update = self._update_for(active, incident)
        return [update] if update is not None else []

    def _update_for(self, active, incident):
        terms = self._incident_terms(incident)
        count = self._qualifying_count(incident)
        added = tuple(t for t in terms if t not in active.sent_terms)
        higher = SEVERITY_ORDER[incident.severity] > SEVERITY_ORDER[active.sent_level]
        if SEVERITY_ORDER[incident.severity] < SEVERITY_ORDER[active.sent_level]:
            print(
                f"[INCIDENT] update_kept_level event={active.event_id} "
                f"sent={active.sent_level} now={incident.severity}"
            )
        if not added and count <= active.sent_count and not higher:
            return None
        active.update_seq += 1
        active.sent_terms = tuple(active.sent_terms) + added
        active.sent_count = max(active.sent_count, count)
        if higher:
            active.sent_level = incident.severity
        update = AlertUpdate(
            event_id=active.event_id,
            update_id=str(uuid5(
                NAMESPACE_URL, f"echosense:{active.event_id}:update:{active.update_seq}",
            )),
            sequence=active.update_seq,
            added_terms=added,
            count=active.sent_count,
            severity=incident.severity if higher else None,
            incident=incident,
        )
        print(
            f"[INCIDENT] update event={update.event_id} seq={update.sequence} "
            f"added_terms={len(added)} count={update.count} "
            f"severity={update.severity or 'unchanged'}"
        )
        return update

    def _finalize_locked(self, final_monotonic, *, reactions_until=None):
        active = self._active
        if active is None:
            raise RuntimeError("there is no active incident")
        finalized, fusion = self._build_locked(
            active, final_monotonic, reactions_until=reactions_until, keep_audio=False,
        )
        if finalized is None:
            # No qualifying text (sound only): never sent, and nothing is
            # recorded for the duplicate guard.
            active.audio_context.clear()
            self._active = None
            print(
                f"[INCIDENT] suppressed event={active.event_id} "
                f"reasons={','.join(fusion.reasons)}"
            )
            return None
        self._active = None
        if finalized.text_evidence:
            self._last_text_incident = ClosedTextIncident(
                event_id=finalized.event_id,
                closed_monotonic=final_monotonic,
                terms=frozenset(
                    term
                    for item in finalized.text_evidence
                    for term in item.decision_terms
                ),
                severity=finalized.severity,
            )
        self._finalized_count += 1
        print(
            f"[INCIDENT] finalized event={finalized.event_id} "
            f"severity={finalized.severity} text={len(finalized.text_evidence)} "
            f"acoustic={len(finalized.acoustic_evidence)}"
        )
        tone = finalized.tone
        print(
            f"[TONE] event={finalized.event_id} severity={finalized.severity} "
            f"angry_tone={str(bool(getattr(tone, 'angry_tone', False))).lower()} "
            f"laughter={str(bool(getattr(tone, 'laughter', False))).lower()} "
            f"emotion={getattr(tone, 'emotion_label', 'unknown')} "
            f"reason=\"{finalized.summary}\""
        )
        if active.emitted:
            # The alert already went out: send only what changed since.
            return self._update_for(active, finalized)
        return finalized

    def next_due(self, now=None):
        """Monotonic time the active incident may close next, or None."""

        with self._lock:
            active = self._active
            if active is None:
                return None
            current = self._monotonic_clock() if now is None else float(now)
            due = min(active.close_deadline, active.hard_deadline)
            if (
                current >= due
                and not active.urgent
                and self._waiting_for_arrival(active, current)
            ):
                # Held open for a pending utterance: its submit wakes us.
                due = active.hard_deadline
            return due

    def wait_until_due(self, max_wait=1.0):
        """Block until the next close is due or the state changes (no polling)."""

        self._wake.clear()
        due = self.next_due()
        timeout = max_wait if due is None else max(0.0, min(max_wait, due - self._monotonic_clock()))
        if timeout > 0:
            self._wake.wait(timeout)

    def _dispatch(self, finalized):
        if self.finalizer is None:
            return
        for incident in finalized:
            try:
                succeeded = self.finalizer(incident)
            except Exception as exc:
                print(
                    f"[OUTBOX] enqueue failed event={incident.event_id} "
                    f"error={type(exc).__name__}"
                )
                continue
            print(
                f"[OUTBOX] enqueue result event={incident.event_id} "
                f"queued={str(bool(succeeded)).lower()}"
            )

    def tick(self, now=None):
        with self._lock:
            finalized = self._finalize_due_locked(
                self._monotonic_clock() if now is None else float(now)
            )
        self._dispatch(finalized)
        return tuple(finalized)

    def force_finalize(self, now=None):
        with self._lock:
            if self._active is None:
                return ()
            current = self._monotonic_clock() if now is None else float(now)
            final_time = min(max(current, self._active.trigger_monotonic), self._active.hard_deadline)
            finalized = tuple(
                item
                for item in (self._finalize_locked(final_time),)
                if item is not None
            )
        self._dispatch(finalized)
        return finalized

    def shutdown(self, *, finalize_active=False):
        finalized = self.force_finalize() if finalize_active else ()
        with self._lock:
            if self._active is not None:
                self._active.audio_context.clear()
                self._active = None
            self._closed = True
        self._wake.set()
        return finalized


class CoordinatorAudioWorker:
    """Move bounded source frames into active RAM context off capture thread."""

    def __init__(self, coordinator, frame_queue):
        self.coordinator = coordinator
        self.frame_queue = frame_queue
        self._stop_event = threading.Event()
        self._thread = None
        self.error = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.error = None
        self._thread = threading.Thread(
            target=self._run,
            name="coordinator-audio-context",
        )
        self._thread.start()

    def _run(self):
        try:
            while not self._stop_event.is_set():
                try:
                    frame = self.frame_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                self.coordinator.observe_audio(frame)
        except Exception as exc:
            self.error = exc
            self._stop_event.set()
            print(f"[INCIDENT] audio_worker_error={type(exc).__name__}")

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._thread = None
