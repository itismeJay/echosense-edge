"""A8: action_needed flag (never changes IF an alert is sent or its level)."""

from datetime import datetime, timezone
from unittest import mock
import os
import unittest

from detection import action_needed
from sender.payload_v2 import build_alert_payload_v2, validate_alert_payload_v2
from tests.test_accuracy_context import CoordinatorHarness
from tests.test_duplicate_guard_and_tone import Speech


def flags(incident):
    return action_needed.ACTION_MARKER in incident.supporting_evidence, \
        action_needed.reason_from_evidence(incident.supporting_evidence)


def one(transcript):
    harness = CoordinatorHarness()
    harness.text(Speech()(transcript, 2.0))
    finalized = harness.finish(30)
    assert len(finalized) == 1, transcript
    return finalized[0]


class CategoryTests(unittest.TestCase):
    def test_threats_flagged(self):
        for text in ("patyon tika", "papatayin kita", "i will kill you"):
            with self.subTest(text=text):
                incident = one(text)
                self.assertEqual(incident.severity, "HIGH")
                self.assertEqual(flags(incident), (True, "threat"))

    def test_self_harm_flagged(self):
        for text in ("magpakamatay na lang ka", "magpakamatay ka na", "kill yourself"):
            with self.subTest(text=text):
                self.assertEqual(flags(one(text)), (True, "self-harm"))

    def test_extortion_flagged(self):
        for text in ("ihatag imong kwarta kung dili bunalan tika", "akin na pera mo"):
            with self.subTest(text=text):
                self.assertTrue(flags(one(text))[0])

    def test_high_slur_flagged(self):
        for text in ("bayot ka", "bakla ka"):
            with self.subTest(text=text):
                incident = one(text)
                self.assertEqual(incident.severity, "HIGH")
                self.assertEqual(flags(incident), (True, "slur aimed or repeated"))

    def test_plain_medium_insult_not_flagged(self):
        for text in ("bogo ka", "tanga ka", "you're so stupid"):
            with self.subTest(text=text):
                incident = one(text)
                self.assertEqual(incident.severity, "MEDIUM")
                self.assertEqual(flags(incident), (False, ""))

    def test_needs_review_never_flagged(self):
        tracker = action_needed.RepeatedHighTracker(10)
        self.assertEqual(action_needed.decide(
            "LOW", {"threat_like_phrase": ("patyon tika",)},
            ("needs_review:true",), tracker, 0.0,
        ), [])

    def test_fuzzy_low_threat_guess_not_flagged(self):
        self.assertEqual(action_needed.category_reasons(
            "LOW", {"threat_like_phrase": ("patyon tika",)}, (),
        ), [])


class RepeatedHighTests(unittest.TestCase):
    def run_pair(self, gap_seconds):
        harness = CoordinatorHarness()
        say = Speech()
        harness.text(say("bogo ka, bogo ka talaga", 2.0))
        harness.finish(30)
        later = 2.0 + gap_seconds
        harness.text(say("you're so stupid, you're so stupid talaga", later))
        return harness.finish(later + 30)

    def test_second_high_in_window_flagged(self):
        first, second = self.run_pair(300)
        self.assertEqual((first.severity, second.severity), ("HIGH", "HIGH"))
        self.assertEqual(flags(first), (False, ""))
        self.assertEqual(flags(second), (True, "repeated HIGH x2 in 10 min"))

    def test_outside_window_not_flagged(self):
        first, second = self.run_pair(11 * 60)
        self.assertEqual((first.severity, second.severity), ("HIGH", "HIGH"))
        self.assertEqual(flags(second), (False, ""))

    def test_window_setting(self):
        with mock.patch.dict(os.environ, {"ECHOSENSE_ACTION_REPEAT_WINDOW_MIN": "20"}):
            first, second = self.run_pair(11 * 60)
        self.assertEqual(flags(second), (True, "repeated HIGH x2 in 20 min"))

    def test_threat_and_repeat_reasons_combine(self):
        tracker = action_needed.RepeatedHighTracker(10)
        categories = {"threat_like_phrase": ("patyon tika",)}
        action_needed.decide("HIGH", categories, (), tracker, 0.0)
        action_needed.decide("HIGH", categories, (), tracker, 60.0)
        self.assertEqual(
            action_needed.decide("HIGH", categories, (), tracker, 120.0),
            ["threat", "repeated HIGH x3 in 10 min"],
        )


class PayloadTests(unittest.TestCase):
    def build(self, supporting):
        now = datetime(2026, 12, 2, tzinfo=timezone.utc)
        body = build_alert_payload_v2(
            event_id="3aa32873-5b19-44f0-8909-9071721ba186", trigger_type="KEYWORD",
            severity="HIGH", event_start_timestamp=now, event_end_timestamp=now,
            device_identifier="es-test", detected_words=["patyon tika"],
            severity_evidence={"level": "HIGH", "reasons": ["r"],
                               "supporting_evidence": list(supporting)},
        )
        validate_alert_payload_v2(body)
        return body

    def test_evidence_always_top_level_only_when_enabled(self):
        marks = list(action_needed.evidence(["threat"]))
        with mock.patch.dict(os.environ):
            os.environ.pop("ECHOSENSE_ALERT_ACTION_NEEDED_FIELD", None)
            body = self.build(marks)
        self.assertIn("action_needed:true", body["severity_evidence"]["supporting_evidence"])
        self.assertNotIn("action_needed", body)
        with mock.patch.dict(os.environ, {"ECHOSENSE_ALERT_ACTION_NEEDED_FIELD": "true"}):
            body = self.build(marks)
            self.assertIs(body["action_needed"], True)
            self.assertEqual(body["action_needed_reason"], "threat")
            self.assertNotIn("action_needed", self.build(marks + ["needs_review:true"]))
            self.assertNotIn("action_needed", self.build([]))


if __name__ == "__main__":
    unittest.main()
