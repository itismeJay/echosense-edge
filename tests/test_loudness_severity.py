"""A6: severity by loudness relative to the room noise floor."""

from datetime import datetime, timezone
from unittest import mock
import os
import unittest

from detection import tone_vote
from detection.context_adjust import LOUD_REASON, SOFT_REASON
from detection.fusion import fuse_event_evidence
from detection.text_detector import TextDetector
from model.emotion_recognizer import RoomFloor, snr_db
from tests.tone_helpers import with_tone

CALM = {"emotion": {"status": "ok", "label": "neutral", "score": 0.9,
                    "scores": {"angry": 0.01, "neutral": 0.9}, "ms": 100}}


def signals(snr, ratio):
    return dict(CALM, rms={"utterance_rms": 0.1, "baseline_rms": 0.1,
                           "ratio": ratio, "baseline_count": 20,
                           "floor_rms": 0.005, "snr_db": snr, "floor_count": 20})


LOUD = signals(32.0, 2.2)
NORMAL = signals(18.0, 1.0)
SOFT = signals(5.0, 0.4)

AIMED_INSULTS = ("bogo ka", "ang baho mo", "you're so stupid")
THREATS = ("patyon tika", "papatayin kita", "i will kill you")


def fuse(text, tone):
    detector = TextDetector()
    evidence = detector.analyze_transcript(
        text, observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        observed_monotonic=0.0,
    )
    assert evidence.qualifies_to_open, text
    return fuse_event_evidence(
        (with_tone(evidence, tone),), (), duration_seconds=1.0,
    )


class LoudnessClassTests(unittest.TestCase):
    def test_relative_to_floor_and_usual_speech(self):
        th = tone_vote.LoudnessThresholds()
        self.assertEqual(tone_vote.loudness(LOUD, th)[0], tone_vote.LOUD)
        self.assertEqual(tone_vote.loudness(NORMAL, th)[0], tone_vote.NORMAL)
        self.assertEqual(tone_vote.loudness(SOFT, th)[0], tone_vote.SOFT)
        # Far microphone: low above the floor but usual for this room.
        self.assertEqual(tone_vote.loudness(signals(5.0, 1.0), th)[0], tone_vote.NORMAL)
        # Soft needs the usual-speech median to be known.
        self.assertEqual(tone_vote.loudness(signals(5.0, None), th)[0], tone_vote.NORMAL)
        self.assertEqual(tone_vote.loudness(CALM, th)[0], tone_vote.UNKNOWN)

    def test_thresholds_from_environment(self):
        th = tone_vote.LoudnessThresholds.from_environment({
            "ECHOSENSE_LOUD_SNR_DB": "40", "ECHOSENSE_SOFT_SNR_DB": "3",
            "ECHOSENSE_LOUDNESS_SEVERITY": "false",
        })
        self.assertEqual((th.loud_db, th.soft_db, th.enabled), (40.0, 3.0, False))
        self.assertEqual(tone_vote.loudness(LOUD, th)[0], tone_vote.NORMAL)

    def test_room_floor_is_median_of_quiet_frames(self):
        floor = RoomFloor(size=10, min_count=3)
        for value in (0.01, 0.02, 0.01):
            self.assertIsNone(floor.observe(value)[0])
        self.assertAlmostEqual(floor.observe(0.5)[0], 0.01)
        self.assertAlmostEqual(snr_db(0.1, 0.01), 20.0)


class LoudnessSeverityTests(unittest.TestCase):
    def test_aimed_insult_loud_up_normal_same_soft_down(self):
        for text in AIMED_INSULTS:
            with self.subTest(text=text):
                normal = fuse(text, NORMAL)
                self.assertEqual(normal.level, "MEDIUM")
                loud = fuse(text, LOUD)
                self.assertEqual(loud.level, "HIGH")
                self.assertIn(LOUD_REASON, loud.reasons)
                self.assertIn(LOUD_REASON, loud.summary)
                soft = fuse(text, SOFT)
                self.assertEqual(soft.level, "LOW")
                self.assertIn(SOFT_REASON, soft.reasons)
                self.assertTrue(soft.deliver)

    def test_threats_stay_high_at_every_loudness(self):
        for text in THREATS:
            for tone in (LOUD, NORMAL, SOFT):
                with self.subTest(text=text, tone=tone["rms"]["snr_db"]):
                    decision = fuse(text, tone)
                    self.assertEqual(decision.level, "HIGH")
                    self.assertNotIn(SOFT_REASON, decision.reasons)

    def test_soft_never_lowers_an_aimed_slur(self):
        decision = fuse("bayot ka", SOFT)
        self.assertEqual(decision.level, "HIGH")

    def test_soft_low_stays_low_and_is_sent(self):
        decision = fuse("yawa", SOFT)
        self.assertEqual(decision.level, "LOW")

    def test_switch_off_restores_word_level(self):
        with mock.patch.dict(os.environ, {"ECHOSENSE_LOUDNESS_SEVERITY": "false"}):
            self.assertEqual(fuse("bogo ka", LOUD).level, "MEDIUM")
            self.assertEqual(fuse("bogo ka", SOFT).level, "MEDIUM")


if __name__ == "__main__":
    unittest.main()
