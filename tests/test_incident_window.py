"""Incident window counts from arrival while Claude runs (audit #260/#266)."""

from dataclasses import replace
import unittest

from detection.context_adjust import PLAYFUL_REASON
from detection.coordinator import EventCoordinator
from detection.fusion import MOCKING_REASON, fuse_event_evidence
from detection.llm_semantic import parse_judgement
from tests.test_llm_semantic import analyze, judgement
from tests.test_playful_distress import LAUGH, heard

INSULT = judgement("insult", 0.9, targeted=True)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def coordinator():
    clock, finalized = Clock(), []
    return clock, finalized, EventCoordinator(monotonic_clock=clock, finalizer=finalized.append)


class SlowClaudeWindowTests(unittest.TestCase):
    def _run(self, *, with_reaction):
        clock, finalized, coord = coordinator()
        insult = analyze("Bogo ka", INSULT, at=0.0)
        coord.note_text_arrival(0.0)
        if with_reaction:
            reaction = analyze("tama na", None, at=0.8, mode="off")
            self.assertTrue(reaction.victim_reaction)
            self.assertFalse(reaction.qualifies_to_open)
            clock.now = 0.8
            coord.note_text_arrival(0.8, reaction)
        clock.now = 2.5  # Claude answers for "Bogo ka" 2.5 s later
        coord.submit_text(insult)
        coord.tick()
        if with_reaction:
            self.assertEqual(finalized, [])  # "tama na" still in flight
            clock.now = 2.7
            coord.submit_text(analyze("tama na", judgement("none"), at=0.8))
        coord.tick()
        self.assertEqual(len(finalized), 1)
        return finalized[0]

    def test_reaction_after_slow_claude_raises_one_level(self):
        base = self._run(with_reaction=False)
        raised = self._run(with_reaction=True)
        order = ["LOW", "MEDIUM", "HIGH"]
        self.assertEqual(order.index(raised.severity), order.index(base.severity) + 1)
        self.assertEqual(len(raised.text_evidence), 1)  # reaction not in payload

    def test_window_still_closes_at_hard_maximum(self):
        clock, finalized, coord = coordinator()
        coord.note_text_arrival(0.0)
        coord.note_text_arrival(0.5)  # never submitted
        clock.now = 1.0
        coord.submit_text(analyze("Bogo ka", INSULT, at=0.0))
        clock.now = 5.9
        coord.tick()
        self.assertEqual(finalized, [])
        clock.now = 6.0
        coord.tick()
        self.assertEqual(len(finalized), 1)

    def test_threat_fast_lane_does_not_wait(self):
        clock, finalized, coord = coordinator()
        coord.note_text_arrival(0.0)
        coord.note_text_arrival(0.5)
        clock.now = 0.6
        coord.submit_text(analyze("Patyon tika", judgement("threat", 0.95, targeted=True), at=0.0))
        self.assertEqual(len(finalized), 1)
        self.assertEqual(finalized[0].severity, "HIGH")

    def test_reaction_before_the_insult_does_not_count(self):
        clock, finalized, coord = coordinator()
        coord.note_text_arrival(0.0, analyze("tama na", None, at=0.0, mode="off"))
        clock.now = 1.0
        coord.submit_text(analyze("tama na", judgement("none"), at=0.0))
        coord.note_text_arrival(1.0)
        clock.now = 1.2
        coord.submit_text(analyze("Bogo ka", INSULT, at=1.0))
        clock.now = 3.0
        coord.tick()
        self.assertNotIn("victim_reaction_in_incident", finalized[0].supporting_evidence)


class ReasonCleanupTests(unittest.TestCase):
    def test_stray_brace_stripped(self):
        raw = ('{"label":"insult","targeted":true,"victim_distress":false,'
               '"confidence":0.9,"reason":"Name-calling aimed at a classmate, not banter.}"}')
        self.assertEqual(parse_judgement(raw, model_id="m").reason,
                         "Name-calling aimed at a classmate, not banter.")

    def test_joke_cue_drops_mocking_reason(self):
        mocking = fuse_event_evidence((heard("bobo ka haha", tone=LAUGH),), (), duration_seconds=2.0)
        self.assertIn(MOCKING_REASON, mocking.reasons)
        joke = fuse_event_evidence((heard("bobo ka haha, joke lang", tone=LAUGH),), (),
                                   duration_seconds=2.0)
        self.assertIn(PLAYFUL_REASON, joke.reasons)
        self.assertNotIn(MOCKING_REASON, joke.reasons)
        self.assertNotIn("mocking with laughter", joke.summary)


if __name__ == "__main__":
    unittest.main()
