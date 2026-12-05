"""A5: playful vs real (laughter/banter lower, distress raises, distress wins)."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import mock
import os
import unittest

from detection.context_adjust import (
    CRYING_NOTE, LAUGHTER_NOTE, has_banter_text, PLAYFUL_REASON, REACTION_NOTE, REPEAT_NOTE, is_reaction,
)
from detection.evidence import LLMJudgement
from detection.fusion import fuse_event_evidence
from detection.text_detector import TextDetector
from tests.test_loudness_severity import LOUD, NORMAL, SOFT
from tests.tone_helpers import with_tone

T0 = datetime(2026, 12, 2, tzinfo=timezone.utc)
LAUGH = dict(NORMAL, yamnet={"shout_score": 0.0, "laughter_score": 0.9,
                             "laughter_label": "Laughter"})
LAUGH_LOUD = dict(LOUD, yamnet=LAUGH["yamnet"])

AIMED = ("bogo ka", "ang baho mo", "you're so stupid")
THREATS = ("patyon tika", "papatayin kita", "i will kill you")
REACTIONS = ("tama na", "hunong na", "undang", "ayaw!", "tigil na", "stop it",
             "huwag po", "please stop")


def heard(text, at=0.0, tone=NORMAL, llm=None):
    detector = TextDetector()
    evidence = detector.analyze_transcript(
        text, observed_at=T0 + timedelta(seconds=at), observed_monotonic=at,
    )
    evidence = with_tone(evidence, tone)
    return replace(evidence, llm=llm) if llm is not None else evidence


def fuse(*items):
    return fuse_event_evidence(tuple(items), (), duration_seconds=2.0)


def judged(label, confidence=0.9):
    return LLMJudgement(status="classified", label=label, confidence=confidence,
                        model_id="test")


class ReactionWordsTests(unittest.TestCase):
    def test_victim_reactions(self):
        for text in REACTIONS:
            self.assertTrue(is_reaction(text), text)
        for text in ("ayaw ug duol nako", "bogo ka", "stopwatch", "undangan"):
            self.assertFalse(is_reaction(text), text)


class PlayfulTests(unittest.TestCase):
    def test_laughter_alone_never_lowers(self):
        # "Bogo ka" aimed + laughter, no Haiku: mocking with laughter, MEDIUM.
        for text in ("Bogo ka",) + AIMED:
            with self.subTest(text=text):
                decision = fuse(heard(text, tone=LAUGH))
                self.assertEqual(decision.level, "MEDIUM")
                self.assertTrue(decision.deliver)
                self.assertNotIn(PLAYFUL_REASON, decision.reasons)
                self.assertIn(LAUGHTER_NOTE, decision.reasons)
                self.assertIn("mocking with laughter", decision.summary.lower())

    def test_laughter_with_harmful_ai_label_is_not_playful(self):
        decision = fuse(heard("bogo ka", tone=LAUGH, llm=judged("insult")))
        self.assertEqual(decision.level, "MEDIUM")
        self.assertNotIn(PLAYFUL_REASON, decision.reasons)

    def test_banter_with_angry_aimed_tone_stays_high(self):
        from tests.tone_helpers import ANGRY_SHOUT
        decision = fuse(heard("bogo ka", tone=ANGRY_SHOUT, llm=judged("banter")))
        self.assertEqual(decision.level, "HIGH")

    def test_banter_label_never_drops_below_low(self):
        decision = fuse(heard("bogo ka", llm=judged("banter")))
        self.assertEqual(decision.level, "LOW")
        self.assertTrue(decision.deliver)

    def test_threats_unaffected(self):
        for text in THREATS:
            with self.subTest(text=text):
                self.assertEqual(fuse(heard(text, tone=LAUGH)).level, "HIGH")
                self.assertEqual(
                    fuse(heard(text, tone=LAUGH, llm=judged("banter"))).level, "HIGH",
                )


class DistressTests(unittest.TestCase):
    def test_victim_reaction_raises_one_level(self):
        for reaction in REACTIONS:
            with self.subTest(reaction=reaction):
                decision = fuse(heard("bogo ka"), heard(reaction, at=1.0))
                self.assertEqual(decision.level, "HIGH")
                self.assertTrue(
                    {REACTION_NOTE, "possible victim distress"} & set(decision.reasons)
                )

    def test_crying_tag_raises(self):
        crying = replace(heard("bogo ka"), audio_tags=())
        other = with_tone(heard("uhh", at=1.0), NORMAL, tags=("crying",))
        decision = fuse(crying, other)
        self.assertEqual(decision.level, "HIGH")

    def test_aimed_repeat_in_incident_is_one_level_only(self):
        decision = fuse(heard("bogo ka"), heard("baho ka", at=1.0))
        self.assertEqual(decision.level, "HIGH")
        louder = fuse(heard("yawa ka", tone=LOUD), heard("buang ka", at=1.0))
        self.assertEqual(louder.level, "HIGH")

    def test_unaimed_repeat_in_incident_stays_low(self):
        decision = fuse(heard("bobo"), heard("bobo talaga", at=1.0))
        self.assertEqual(decision.level, "LOW")
        self.assertNotIn(REPEAT_NOTE, decision.reasons)

    def test_distress_wins_over_laughter(self):
        decision = fuse(heard("bogo ka", tone=LAUGH), heard("tama na", at=1.0))
        self.assertEqual(decision.level, "HIGH")
        self.assertNotIn(PLAYFUL_REASON, decision.reasons)

    def test_threats_stay_high_with_distress(self):
        for text in THREATS:
            decision = fuse(heard(text), heard("hunong na", at=1.0))
            self.assertEqual(decision.level, "HIGH")


class CombinedCapTests(unittest.TestCase):
    def test_loud_plus_distress_is_one_level(self):
        decision = fuse(heard("yawa", tone=LOUD), heard("undang", at=1.0))
        self.assertEqual(decision.level, "MEDIUM")

    def test_loud_with_laughter_still_raises(self):
        decision = fuse(heard("bogo ka", tone=LAUGH_LOUD))
        self.assertEqual(decision.level, "HIGH")
        self.assertIn(LAUGHTER_NOTE, decision.reasons)

    def test_soft_with_laughter_is_one_level(self):
        soft_laugh = dict(SOFT, yamnet=LAUGH["yamnet"])
        decision = fuse(heard("you're so stupid", tone=soft_laugh))
        self.assertEqual(decision.level, "LOW")
        self.assertTrue(decision.deliver)

    def test_switch_off(self):
        with mock.patch.dict(os.environ, {"ECHOSENSE_PLAYFUL_DISTRESS": "false"}):
            self.assertEqual(fuse(heard("bogo ka", tone=LAUGH)).level, "MEDIUM")
            self.assertEqual(fuse(heard("yawa"), heard("buang", at=1.0)).level, "LOW")


class BanterTextTests(unittest.TestCase):
    """A5 add-on: the speaker's own words say it is a joke (Haiku off)."""

    def test_banter_cue_lowers_insult_one_level(self):
        for text in ("Bogo ka haha joke lang", "Bogo ka haha, joke lang", "bogo ka char",
                     "Bogo ka, dula2 lang", "Ang tanga mo, biro lang", "ang tanga mo charot",
                     "You're so stupid, jk", "you're so stupid, just kidding"):
            with self.subTest(text=text):
                decision = fuse(heard(text))
                self.assertEqual(decision.level, "LOW")
                self.assertTrue(decision.deliver)
                self.assertIn(PLAYFUL_REASON, decision.reasons)

    def test_never_changes_if_an_alert_is_sent(self):
        for text in ("bobo", "yawa", "bogo ka", "you're so stupid", "patyon tika", "bayot ka"):
            for cue in (" joke lang", ", charot", " jk"):
                with self.subTest(text=text, cue=cue):
                    with mock.patch("detection.context_adjust.playful_text_signs", return_value=False):
                        before = fuse(heard(text + cue)).deliver
                    self.assertEqual(fuse(heard(text + cue)).deliver, before)
        # Bare laughter text is not a cue: mocking with laughter stays MEDIUM.
        for text in ("bobo ka haha", "bogo ka hehe", "bogo ka lol"):
            decision = fuse(heard(text))
            self.assertEqual(decision.level, "MEDIUM", text)
            self.assertNotIn(PLAYFUL_REASON, decision.reasons)

    def test_cue_words(self):
        for text in ("joke lang", "biro lang", "char", "charot", "chos", "dula2 lang",
                     "dula-dula lang", "kidding", "jk"):
            self.assertTrue(has_banter_text(text), text)
        for text in ("Bogo ka", "dula ta", "joke ni siya", "haha", "hehe", "hihi", "lol",
                     "charger", "lola", "hihintayin"):
            self.assertFalse(has_banter_text(text), text)

    def test_threats_never_lowered(self):
        for text in ("Patyon tika joke lang", "papatayin kita, biro lang",
                     "i will kill you, jk"):
            with self.subTest(text=text):
                self.assertEqual(fuse(heard(text)).level, "HIGH")

    def test_aimed_slur_never_lowered(self):
        self.assertEqual(fuse(heard("bayot ka joke lang")).level, "HIGH")

    def test_distress_wins(self):
        for text, reaction in (("Bogo ka joke lang", "tama na"),
                               ("Ang tanga mo, biro lang", "tigil na"),
                               ("You're so stupid, jk", "stop it")):
            with self.subTest(text=text):
                decision = fuse(heard(text), heard(reaction, at=1.0))
                self.assertEqual(decision.level, "HIGH")
                self.assertNotIn(PLAYFUL_REASON, decision.reasons)

    def test_harmful_ai_label_blocks_cue(self):
        decision = fuse(heard("bogo ka joke lang", llm=judged("insult", 0.8)))
        self.assertEqual(decision.level, "MEDIUM")

    def test_angry_aimed_blocks_cue(self):
        from tests.tone_helpers import ANGRY_SHOUT
        self.assertEqual(fuse(heard("bogo ka joke lang", tone=ANGRY_SHOUT)).level, "HIGH")

    def test_one_level_total_with_loudness_and_ai_banter(self):
        self.assertEqual(fuse(heard("bogo ka joke lang", tone=SOFT)).level, "LOW")
        self.assertEqual(fuse(heard("bogo ka joke lang", tone=LOUD)).level, "MEDIUM")
        self.assertEqual(fuse(heard("bogo ka joke lang", llm=judged("banter"))).level, "LOW")


if __name__ == "__main__":
    unittest.main()
