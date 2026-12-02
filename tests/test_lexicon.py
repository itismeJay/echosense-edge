"""The Bisaya Grade 6 lexicon (lexicon/bisaya_bullying.yaml) end to end.

Every phrase goes through the real matcher, severity and fusion policy.
"""

import contextlib
import io
import re
import unittest

from detection.lexicon import CONTEXT, INSULT, LEXICON, SELF_HARM, SWEAR, THREAT
from tests.test_soundalike import sent

# Exclusion phrases with no "you" word are everyday speech too
# ("layo diri ang balay"), so alone they are not sent.
UNTARGETED_CONTEXT_OK = {"layo diri", "palayo diri", "pahawa diha"}


def quiet_sent(text):
    with contextlib.redirect_stdout(io.StringIO()):
        return sent(text)


class LexiconShapeTests(unittest.TestCase):
    def test_every_root_has_at_least_ten_phrases(self):
        short = {r.name: len(r.phrases) for r in LEXICON.roots if len(r.phrases) < 10}
        self.assertEqual(short, {})

    def test_size(self):
        self.assertGreaterEqual(len(LEXICON.phrases), 700)


class LexiconDetectionTests(unittest.TestCase):
    def test_every_phrase_is_sent(self):
        missed = [
            p.text for p in LEXICON.phrases
            if p.text not in UNTARGETED_CONTEXT_OK and not quiet_sent(p.text)[0]
        ]
        self.assertEqual(missed, [])

    def test_threats_and_self_harm_are_high(self):
        wrong = [
            (p.text, quiet_sent(p.text)) for p in LEXICON.phrases
            if p.role in (THREAT, SELF_HARM) and quiet_sent(p.text) != (True, "HIGH")
        ]
        self.assertEqual(wrong, [])

    def test_aimed_insults_are_at_least_medium(self):
        aimed = re.compile(r"\b(ka|nimo|niyo|ninyo|kamo|mo|ikaw|kag)\b")
        wrong = [
            p.text for p in LEXICON.phrases
            if p.role == INSULT and aimed.search(p.text)
            and quiet_sent(p.text)[1] not in ("MEDIUM", "HIGH")
        ]
        self.assertEqual(wrong, [])

    def test_bare_swear_words_are_low(self):
        wrong = [
            p.text for p in LEXICON.phrases
            if p.role == SWEAR and quiet_sent(p.text) != (True, "LOW")
        ]
        self.assertEqual(wrong, [])

    def test_whisper_style_spellings_are_caught(self):
        variants = []
        for p in LEXICON.phrases:
            if p.text in UNTARGETED_CONTEXT_OK:
                continue
            variants.append(re.sub(r"\s+(ka|mo)$", r"\1", p.text))       # joined
            variants.append(p.text.translate(str.maketrans({"o": "u"})))  # o/u
            variants.append(p.text.capitalize().replace("a", "á", 1) + ".")
        caught = sum(quiet_sent(v)[0] for v in variants)
        self.assertGreaterEqual(caught / len(variants), 0.97)


class Grade6SeverityTests(unittest.TestCase):
    def test_slurs_and_baon_extortion_are_high(self):
        for text in ("Bayot kaayo ka.", "Hoy bayot!", "Ka-lakin-on nimo!",
                     "Babayeon ka!", "Negro ka!", "Hatagi ko sa imong baon.",
                     "Ugma, magdala ka og kwarta."):
            with self.subTest(text=text):
                self.assertEqual(quiet_sent(text), (True, "HIGH"))

    def test_friend_requests_are_medium(self):
        for text in ("Pakopyaha ko sa imong assignment.", "Palita ko og snacks sa canteen.",
                     "Ikaw mag-cleaners para nako.", "Ikaw mo-buhat sa akong project."):
            with self.subTest(text=text):
                self.assertEqual(quiet_sent(text), (True, "MEDIUM"))

    def test_affix_forms_and_ta_ka(self):
        for text in ("Kabogo nimo!", "Ka-bogo nimo!", "Pagkabogo gyud nimo.",
                     "Pagka-bogo gyud nimo.", "Ikaw ang pinaka-tambok sa klase.",
                     "Hungoga nimo uy!", "Kangil-ad nimo!"):
            with self.subTest(text=text):
                self.assertEqual(quiet_sent(text), (True, "MEDIUM"))
        for text in ("Sumbagon ta ka!", "Tamparon ta ka unya.", "Gusto ka mabunalan?"):
            with self.subTest(text=text):
                self.assertEqual(quiet_sent(text), (True, "HIGH"))

    def test_negated_slur_does_not_alert(self):
        self.assertFalse(quiet_sent("dili ka bayot")[0])


class LexiconFalseAlarmTests(unittest.TestCase):
    def test_everyday_sentences_never_alert(self):
        alarms = [
            (root.name, text) for root in LEXICON.roots for text in root.everyday
            if quiet_sent(text)[0]
        ]
        self.assertEqual(alarms, [])

    def test_end_only_phrase_alerts_only_at_the_end_of_a_sentence(self):
        # "pangita nimo oy" = how ugly you are; with more words after it,
        # "pangita" is "look for" ("pangita nimo oy ang libro").
        self.assertIn("pangita nimo oy", LEXICON.end_only)
        for text in ("Pangita nimo oy.", "pangita nimo uy!"):
            with self.subTest(text=text):
                self.assertEqual(quiet_sent(text), (True, "MEDIUM"))
        # Still sent after a lead-in; "hala" is an excitement marker (LOW).
        self.assertTrue(quiet_sent("Hala, pangita nimo oy.")[0])
        for text in (
            "Pangita nimo oy ang libro.",
            "Pangita nimo oy, ang imong bag.",
            "Pangitaa nimo oy ang libro.",
        ):
            with self.subTest(text=text):
                self.assertFalse(quiet_sent(text)[0])

    def test_end_only_rule_also_holds_for_backend_terms(self):
        import model.monitored_terms as monitored_terms
        from model.blacklist import check_transcript

        previous = monitored_terms.get_backend_terms()
        monitored_terms.replace_backend_terms(
            [{"term_id": 9001, "slur_text": "pangita nimo oy", "language": "ceb"}]
        )
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = check_transcript("Pangita nimo oy ang libro.")
            self.assertEqual(result["detected_words"], [])
            self.assertEqual(result["matched_terms"], [])
        finally:
            monitored_terms.replace_backend_terms(
                [
                    {"term_id": t.term_id, "slur_text": t.term, "language": t.language}
                    for t in previous
                ]
            )

    def test_negated_insults_do_not_alert(self):
        for text in ("dili ka bogo", "dili man ka bogo uy", "dili ka buang"):
            with self.subTest(text=text):
                self.assertFalse(quiet_sent(text)[0])


def heard(text, times=1, laughter=False):
    """Level of the last hearing on one detector if sent, else None."""

    from datetime import datetime, timezone

    from detection.fusion import fuse_event_evidence
    from detection.text_detector import TextDetector

    detector = TextDetector()
    when = datetime(2026, 11, 25, tzinfo=timezone.utc)
    level = None
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(times):
            evidence = detector.analyze_transcript(
                text + (" haha" if laughter else ""),
                observed_at=when, observed_monotonic=float(i * 60),
            )
            level = None
            if evidence.qualifies_to_open:
                decision = fuse_event_evidence((evidence,), (), duration_seconds=1.0)
                level = decision.level if decision.deliver else None
                last = decision
    heard.last = last if level else None
    return level


class LexiconV5Tests(unittest.TestCase):
    """A4 v5 phrases (lexicon/v5): merge, severity map and trigger rules."""

    @classmethod
    def setUpClass(cls):
        import model.blacklist  # noqa: F401  (registers the existing lists)
        from detection import lexicon_v5

        cls.v5 = lexicon_v5
        cls.data = lexicon_v5.V5

    def test_merge_counts(self):
        self.assertEqual(self.data.raw_count, 1333)
        self.assertGreaterEqual(self.data.exact_duplicates, 28)
        self.assertGreater(len(self.v5.active_phrases()), 1000)

    def test_every_safe_sentence_never_alerts(self):
        self.assertEqual(len(self.data.safe_sentences), 63)
        alarms = [text for text, _word, _lang in self.data.safe_sentences if quiet_sent(text)[0]]
        self.assertEqual(alarms, [])

    def test_patterns_compile_and_never_match_safe_or_everyday(self):
        never = [self.v5.fold(t) for t in self.v5.everyday_sentences()]
        for pattern in self.data.patterns:
            with self.subTest(pattern=pattern.id):
                self.assertEqual([t for t in never if pattern.regex.search(t)], [])
        # Rejected: they match "imong mama nagtawag nimo" / a sentence about the word.
        self.assertEqual(
            set(self.data.rejected_patterns), {"imong_mama_any", "esmiringhoy"},
        )
        self.assertEqual(len(self.data.patterns), 20)

    def test_categories_and_draft_source_are_kept(self):
        phrase = self.data.phrases["amang ka"]
        self.assertEqual((phrase.category, phrase.source, phrase.lang),
                         ("appearance", "draft", "ceb"))
        self.assertEqual(
            {p.category for p in self.data.phrases.values()} - {"mixed"},
            {"family", "appearance", "hygiene", "threat", "exclusion",
             "intelligence", "lgbt_slur", "profanity", "poverty", "self_harm",
             "disability"},
        )
        self.assertEqual(heard("Amang ka?"), "MEDIUM")
        self.assertIn("category:appearance", heard.last.supporting_evidence)
        self.assertIn("term_source:draft", heard.last.supporting_evidence)

    def test_severity_map(self):
        level = self.v5.level_for
        self.assertEqual(level(1, "exclusion", "x"), "LOW")
        self.assertEqual(level(2, "appearance", "x"), "MEDIUM")
        self.assertEqual(level(3, "profanity", "x"), "MEDIUM")
        self.assertEqual(level(3, "lgbt_slur", "x"), "HIGH")
        self.assertEqual(level(3, "family", "yawa imong papa"), "HIGH")
        self.assertEqual(level(3, "family", "imong papa hubog"), "MEDIUM")
        self.assertEqual(level(4, "threat", "x"), "HIGH")
        self.assertEqual(level(5, "self_harm", "x"), "HIGH")

    def test_self_harm_is_high_with_action_needed(self):
        self.assertEqual(heard("Magpakamatay ka na lang."), "HIGH")
        self.assertIn("action_needed:self_harm", heard.last.supporting_evidence)

    def test_directed_needs_an_aimed_marker(self):
        self.assertIsNone(heard("Anak sa kabit!"))        # not aimed: no alert
        self.assertEqual(heard("Pinulot ka lang sa basurahan."), "MEDIUM")

    def test_slurs_alone_medium_aimed_or_repeated_high(self):
        for text in ("Bakla!", "Bayot!", "Faggot!"):
            with self.subTest(text=text):
                self.assertEqual(heard(text), "MEDIUM")
        for text in ("Bakla ka!", "Hoy bayot!", "You faggot!", "Bakla! Bakla!"):
            with self.subTest(text=text):
                self.assertEqual(heard(text), "HIGH")
        self.assertEqual(heard("Faggot!", times=2), "HIGH")
        self.assertIsNone(heard("dili ka bayot"))

    def test_directed_hostile(self):
        # Aimed and calm: MEDIUM, like any aimed insult; no review flag.
        self.assertEqual(heard("Amang ka?"), "MEDIUM")
        self.assertNotIn("needs_review:true", heard.last.supporting_evidence)
        # Laughter (mocking) stays MEDIUM; a repeat raises it to HIGH.
        # "haha" in the text is an A5 banter cue: one level down, still sent.
        self.assertEqual(heard("Amang ka?", laughter=True), "LOW")
        self.assertEqual(heard("Amang ka?", times=2), "HIGH")

    def test_repeat_raises_only_once(self):
        # "repeated" rule met on the 3rd hearing: mapped level, no extra +1.
        level = heard("Nobody asked you.", times=3)
        self.assertNotIn("repeated", heard.last.reasons)
        self.assertEqual(level, self.data.phrases["nobody asked you"].level)

    def test_existing_behaviour_unchanged(self):
        self.assertEqual(heard("Bogo ka gyud."), "MEDIUM")
        self.assertEqual(heard("Patyon tika!"), "HIGH")
        self.assertEqual(heard("Ka-bogo nimo uy!"), "MEDIUM")
        everyday = [t for t in self.v5.everyday_sentences() if quiet_sent(t)[0]]
        self.assertEqual(everyday, [])

    def test_repeated_needs_three_hearings(self):
        self.assertIsNone(heard("Nobody asked you."))
        self.assertIsNone(heard("Nobody asked you.", times=2))
        self.assertIsNotNone(heard("Nobody asked you.", times=3))

    def test_expression_only_never_alerts_alone(self):
        for text in ("Kumusta imong mama?", "Your mom is here.", "Imong mama!"):
            with self.subTest(text=text):
                self.assertFalse(quiet_sent(text)[0])
        # With an insult it does: v5 pattern imong_mama_insult.
        self.assertTrue(quiet_sent("Imong mama kay bogo")[0])

    def test_asr_spelling_variants_are_aliases(self):
        from detection.soundalike import MISHEARINGS

        self.assertEqual(MISHEARINGS["esmeringgoy"], "esmiringhoy")
        self.assertEqual(MISHEARINGS["sumbagon tka"], "sumbagon tika")
        self.assertEqual(heard("Esmeringgoy ka!"), "HIGH")


if __name__ == "__main__":
    unittest.main()
