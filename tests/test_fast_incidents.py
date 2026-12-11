"""Early alert + alert updates: faster, with the same final decision.

With ``early_alert`` the first decided hit is sent at once and later hits of
the same incident go out as updates (added terms, count, severity only if
higher). The effective decision (max level sent, every term, hit count) must
equal what the windowed close sends with ``early_alert`` off.
"""

from dataclasses import replace
import json
import threading
import unittest
from unittest import mock

from config import DetectionRuntimeConfig
from detection.coordinator import EventCoordinator
from detection.evidence import AlertUpdate, FinalizedIncident
from detection.llm_semantic import (
    MINIMAL_MAX_TOKENS,
    MINIMAL_OUTPUT_SCHEMA,
    OUTPUT_SCHEMA,
    ClaudeSemanticClient,
    SemanticInput,
    parse_judgement,
)
from sender.http_client import deliver_alert_update
from sender.incident_delivery import alert_update_payload
from sender.outbox import DELIVERED, FAILED_RETRYABLE, PENDING
from sender.http_client import (
    DELIVERED as HTTP_DELIVERED,
    RETRYABLE as HTTP_RETRYABLE,
    DeliveryResult,
)
from tests.test_llm_semantic import analyze, judgement
from tests.test_outbox import DEFAULT_EVENT_ID, OutboxTestCase, test_payload

ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
INSULT = judgement("insult", 0.9, targeted=True)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def coordinator(early):
    clock, out = Clock(), []
    coord = EventCoordinator(
        config=DetectionRuntimeConfig(early_alert=early),
        monotonic_clock=clock,
        finalizer=out.append,
    )
    return clock, out, coord


def terms_of(incident):
    return {
        term
        for item in incident.text_evidence
        if item.qualifies_to_open
        for term in item.decision_terms
    }


def effective(out):
    """Backend view after alerts and updates: [(level, terms, count)] per event."""

    view = {}
    for item in out:
        if isinstance(item, FinalizedIncident):
            assert item.event_id not in view, "one alert per event"
            view[item.event_id] = [
                item.severity, terms_of(item),
                sum(1 for e in item.text_evidence if e.qualifies_to_open),
            ]
        else:
            entry = view[item.event_id]  # never before its alert
            entry[1] |= set(item.added_terms)
            entry[2] = max(entry[2], item.count)
            if item.severity:
                assert ORDER[item.severity] > ORDER[entry[0]]
                entry[0] = item.severity
    return [tuple(v) for v in view.values()]


def windowed_view(out):
    return [
        (i.severity, terms_of(i), sum(1 for e in i.text_evidence if e.qualifies_to_open))
        for i in out
    ]


# Each scenario: list of (time, action, payload). Actions: arrive, submit, tick.
def scenario_single():
    return [(0.0, "arrive", 0.0), (2.0, "submit", ("Bogo ka", INSULT, 0.0)), (3.0, "tick", None)]


def scenario_two_insults():
    return [
        (0.0, "arrive", 0.0),
        (0.6, "submit", ("Bogo ka", INSULT, 0.0)),
        (0.9, "arrive", 0.9),
        (1.3, "submit", ("Buang ka", INSULT, 0.9)),
        (6.5, "tick", None),
    ]


def scenario_reaction():
    return [
        (0.0, "arrive", 0.0),
        (0.5, "submit", ("Bogo ka", INSULT, 0.0)),
        (1.0, "reaction", ("tama na", 1.0)),
        (1.5, "tick", None),
        (1.8, "submit", ("tama na", judgement("none"), 1.0)),
        (3.0, "tick", None),
    ]


def scenario_threat():
    return [
        (0.0, "arrive", 0.0),
        (0.6, "submit", ("Patyon tika", judgement("threat", 0.95, targeted=True), 0.0)),
        (1.0, "tick", None),
    ]


def scenario_repeat():
    return [
        (0.0, "arrive", 0.0),
        (0.5, "submit", ("Bogo ka", INSULT, 0.0)),
        (0.7, "arrive", 0.7),
        (1.2, "submit", ("Bogo ka gyud", INSULT, 0.7)),
        (6.5, "tick", None),
    ]


def scenario_late_second_answer():
    # Both said back to back; the second answer lands after the 1.5 s window.
    return [
        (0.0, "arrive", 0.0),
        (0.05, "arrive", 0.05),
        (1.3, "submit", ("Bogo ka", INSULT, 0.0)),
        (1.9, "submit", ("Buang ka", INSULT, 0.05)),
        (6.5, "tick", None),
    ]


SCENARIOS = {
    "late_second_answer": scenario_late_second_answer,
    "single": scenario_single,
    "two_insults": scenario_two_insults,
    "reaction": scenario_reaction,
    "threat": scenario_threat,
    "repeat": scenario_repeat,
}


def play(steps, early):
    clock, out, coord = coordinator(early)
    sent_at = []
    for at, action, value in steps:
        clock.now = at
        before = len(out)
        if action == "arrive":
            coord.note_text_arrival(value)
        elif action == "reaction":
            text, when = value
            coord.note_text_arrival(when, analyze(text, None, at=when, mode="off"))
        elif action == "submit":
            text, answer, when = value
            coord.submit_text(analyze(text, answer, at=when))
        else:
            coord.tick()
        sent_at.extend([at] * (len(out) - before))
    return out, sent_at


class IdenticalDecisionTests(unittest.TestCase):
    def test_effective_decision_matches_windowed_close(self):
        for name, build in SCENARIOS.items():
            with self.subTest(name):
                windowed, _ = play(build(), early=False)
                fast, _ = play(build(), early=True)
                self.assertEqual(effective(fast), windowed_view(windowed))

    def test_alert_is_sent_when_the_first_hit_is_decided(self):
        for name, build in SCENARIOS.items():
            with self.subTest(name):
                steps = build()
                first_submit = next(at for at, action, _ in steps if action == "submit")
                _, windowed_at = play(steps, early=False)
                fast, fast_at = play(steps, early=True)
                self.assertIsInstance(fast[0], FinalizedIncident)
                self.assertEqual(fast_at[0], first_submit)
                self.assertLessEqual(fast_at[0], windowed_at[0])


class UpdatePathTests(unittest.TestCase):
    def test_second_insult_is_an_update_with_added_term_and_count(self):
        out, _ = play(scenario_two_insults(), early=True)
        self.assertIsInstance(out[0], FinalizedIncident)
        updates = [x for x in out if isinstance(x, AlertUpdate)]
        self.assertEqual(len(updates), 1)
        update = updates[0]
        self.assertEqual(update.event_id, out[0].event_id)
        self.assertEqual(update.count, 2)
        self.assertTrue(update.added_terms)
        self.assertEqual(update.sequence, 1)

    def test_hit_said_inside_the_window_joins_even_when_answered_late(self):
        windowed, _ = play(scenario_late_second_answer(), early=False)
        self.assertEqual(len(windowed), 1)
        self.assertEqual(sum(1 for e in windowed[0].text_evidence if e.qualifies_to_open), 2)
        fast, _ = play(scenario_late_second_answer(), early=True)
        self.assertEqual([type(x).__name__ for x in fast], ["FinalizedIncident", "AlertUpdate"])

    def test_reaction_raises_severity_in_an_update(self):
        out, _ = play(scenario_reaction(), early=True)
        update = [x for x in out if isinstance(x, AlertUpdate)][-1]
        self.assertIsNotNone(update.severity)
        self.assertGreater(ORDER[update.severity], ORDER[out[0].severity])
        self.assertEqual(update.added_terms, ())

    def test_no_update_when_nothing_changes(self):
        out, _ = play(scenario_single(), early=True)
        self.assertEqual(len(out), 1)

    def test_update_payload_and_http_request(self):
        out, _ = play(scenario_two_insults(), early=True)
        update = replace(
            [x for x in out if isinstance(x, AlertUpdate)][0], severity="HIGH",
        )
        payload = alert_update_payload(update)
        self.assertEqual(json.loads(json.dumps(payload)), payload)  # outbox-safe
        calls = []

        class Response:
            status_code = 200

        def post(url, json, headers, timeout):
            calls.append((url, json, headers))
            return Response()

        result = deliver_alert_update(
            payload, api_url="https://backend.example", device_id="dev-1",
            device_key="k", post=post,
        )
        self.assertEqual(result.disposition, HTTP_DELIVERED)
        url, body, headers = calls[0]
        self.assertEqual(url, f"https://backend.example/alerts/{update.event_id}/update")
        # Exactly the backend's AlertIncidentUpdate fields (extra="forbid").
        self.assertLessEqual(set(body), {
            "added_terms", "added_evidence", "occurrence_count",
            "severity", "reason", "observed_at",
        })
        self.assertEqual(body["occurrence_count"], 2)
        self.assertEqual(body["severity"], "high")
        sent_terms = [t["term"] for t in body["added_terms"]]
        self.assertTrue(sent_terms)
        self.assertLessEqual(set(sent_terms), set(update.added_terms))
        self.assertTrue(all("match_type" in t for t in body["added_terms"]))
        self.assertIn("T", body["observed_at"])
        self.assertEqual(headers["Update-Id"], update.update_id)
        self.assertEqual(headers["Idempotency-Key"], update.update_id)
        self.assertEqual(headers["X-EchoSense-Update-Id"], update.update_id)

    def test_severity_omitted_when_not_higher(self):
        payload = alert_update_payload(AlertUpdate(
            event_id=DEFAULT_EVENT_ID, update_id="u", sequence=1,
            added_terms=(), count=3,
        ))
        self.assertNotIn("severity", payload)
        self.assertEqual(payload["occurrence_count"], 3)
        self.assertEqual(payload["added_terms"], [])


class UpdateOutboxTests(OutboxTestCase):
    UPDATE_1 = "0f8fad5b-d9cb-469f-a165-70867728950e"
    UPDATE_2 = "7c9e6679-7425-40de-944b-e07fc1f90ae7"

    def update(self, update_id, count):
        return {"event_id": DEFAULT_EVENT_ID, "update_id": update_id,
                "added_terms": [], "occurrence_count": count,
                "observed_at": "2026-12-11T00:00:00+00:00"}

    def test_update_waits_for_its_alert_then_goes_in_order(self):
        sent = []
        alert_result = [HTTP_RETRYABLE]

        def deliver(payload):
            sent.append(("alert", payload["event_id"]))
            return DeliveryResult(alert_result[0])

        def deliver_update(payload):
            sent.append(("update", payload["update_id"]))
            return DeliveryResult(HTTP_DELIVERED, http_status=200)

        self.outbox.enqueue(test_payload())
        self.outbox.enqueue_update(self.update(self.UPDATE_1, 2))
        self.outbox.enqueue_update(self.update(self.UPDATE_2, 3))
        worker = self.worker(deliver)
        worker._deliver_update = deliver_update
        worker.run_once()
        # Alert failed: neither update may go out before it.
        self.assertEqual(sent, [("alert", DEFAULT_EVENT_ID)])
        self.assertEqual(self.outbox.get_record(self.UPDATE_1).status, PENDING)
        self.assertEqual(
            self.outbox.get_record(DEFAULT_EVENT_ID).status, FAILED_RETRYABLE,
        )
        due = self.outbox.next_attempt_due()
        self.assertEqual(due, self.outbox.next_attempt_due())  # the alert's retry only
        alert_result[0] = HTTP_DELIVERED
        self.clock.advance(seconds=60)
        sent.clear()
        worker.run_once()
        self.assertEqual(sent, [
            ("alert", DEFAULT_EVENT_ID), ("update", self.UPDATE_1), ("update", self.UPDATE_2),
        ])
        self.assertEqual(self.outbox.get_record(self.UPDATE_2).status, DELIVERED)

    def test_update_retries_and_blocks_the_next_one(self):
        self.outbox.enqueue(test_payload())
        self.outbox.enqueue_update(self.update(self.UPDATE_1, 2))
        self.outbox.enqueue_update(self.update(self.UPDATE_2, 3))
        sent = []

        def deliver_update(payload):
            sent.append(payload["update_id"])
            return DeliveryResult(HTTP_RETRYABLE)

        worker = self.worker(lambda _p: DeliveryResult(HTTP_DELIVERED, http_status=201))
        worker._deliver_update = deliver_update
        worker.run_once()
        self.assertEqual(sent, [self.UPDATE_1])
        self.assertEqual(self.outbox.get_record(self.UPDATE_1).status, FAILED_RETRYABLE)
        self.assertEqual(self.outbox.get_record(self.UPDATE_2).status, PENDING)


class MinimalJudgementTests(unittest.TestCase):
    def test_minimal_request_and_identical_parse(self):
        sdk = mock.Mock()
        sdk.messages.create.return_value = mock.Mock(
            stop_reason="end_turn", model="claude-haiku-5-5",
            usage=mock.Mock(input_tokens=90, output_tokens=33,
                            cache_read_input_tokens=4466, cache_creation_input_tokens=0),
            content=[mock.Mock(type="text", text=json.dumps({
                "label": "insult", "targeted": True,
                "victim_distress": False, "confidence": 0.88,
            }))],
        )
        result = ClaudeSemanticClient(client=sdk, with_reason=False).classify(SemanticInput(transcript="Bogok ka."))
        request = sdk.messages.create.call_args.kwargs
        self.assertEqual(request["max_tokens"], MINIMAL_MAX_TOKENS)
        self.assertEqual(request["output_config"]["format"]["schema"], MINIMAL_OUTPUT_SCHEMA)
        self.assertEqual(request["system"][0]["cache_control"], {"type": "ephemeral"})
        full = parse_judgement(json.dumps({
            "label": "insult", "targeted": True, "victim_distress": False,
            "confidence": 0.88, "reason": "",
        }), model_id="claude-haiku-5-5")
        for field in ("status", "label", "targeted", "victim_distress", "confidence", "reason"):
            self.assertEqual(getattr(result, field), getattr(full, field))

    def test_minimal_schema_is_the_full_schema_without_reason(self):
        self.assertEqual(
            set(MINIMAL_OUTPUT_SCHEMA["required"]) | {"reason"},
            set(OUTPUT_SCHEMA["required"]),
        )
        for key, value in MINIMAL_OUTPUT_SCHEMA["properties"].items():
            self.assertEqual(value, OUTPUT_SCHEMA["properties"][key])


class CloseTimerTests(unittest.TestCase):
    def test_wait_returns_when_evidence_arrives(self):
        clock, out, coord = coordinator(True)
        coord.note_text_arrival(0.0)
        done = threading.Event()

        def waiter():
            coord.wait_until_due(max_wait=5.0)
            done.set()

        thread = threading.Thread(target=waiter)
        thread.start()
        coord.submit_text(analyze("Bogo ka", INSULT, at=0.0))
        thread.join(2.0)
        self.assertTrue(done.is_set())

    def test_held_open_incident_waits_for_hard_deadline_not_busy(self):
        clock, out, coord = coordinator(True)
        coord.note_text_arrival(0.0)
        coord.note_text_arrival(0.5)  # still waiting for Claude
        clock.now = 1.0
        coord.submit_text(analyze("Bogo ka", INSULT, at=0.0))
        clock.now = 3.0  # past the 1.5 s window, held for the 0.5 s arrival
        self.assertEqual(coord.next_due(), 6.0)


if __name__ == "__main__":
    unittest.main()
