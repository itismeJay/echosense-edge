"""Run every A4 v5 phrase and safe sentence through the real TextDetector.

    venv/bin/python tools/evaluate_v5.py [--json OUT] [--show N]

Text only, Claude semantic layer off (lexicon rules only), same path as
tools/evaluate_grade6.py. Each phrase is heard once on a fresh detector
("single hearing"); phrases whose trigger rule needs repetition are also
heard 3 times in a row ("3 hearings"). Reports the share of v5 bullying
phrases that alert by language, severity and rule, and every safe or
everyday sentence that alerts (must be 0).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _detector():
    from detection.text_detector import TextDetector

    return TextDetector()


def hear(detector, text, times=1):
    """Level of the last hearing if sent, else None."""

    from detection.fusion import fuse_event_evidence

    when = datetime(2026, 11, 25, tzinfo=timezone.utc)
    detector.clear_context()
    result = None
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(times):
            evidence = detector.analyze_transcript(
                text, observed_at=when, observed_monotonic=float(i * 60),
            )
            if not evidence.qualifies_to_open:
                result = None
                continue
            decision = fuse_event_evidence((evidence,), (), duration_seconds=1.0)
            result = decision.level if decision.deliver else None
    return result


def everyday_lists():
    from detection.lexicon import LEXICON
    from tests.test_soundalike import EVERYDAY

    lexicon = [text for root in LEXICON.roots for text in root.everyday]
    return lexicon + list(EVERYDAY)


def pct(hit, total):
    return f"{hit:4d}/{total:<4d} ({100 * hit / total:5.1f}%)" if total else "   -"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="write per-phrase results here")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args(argv)

    import model.blacklist  # noqa: F401  (registers the existing lists)
    from detection import lexicon_v5

    data = json.loads(lexicon_v5.V5_PATH.read_text(encoding="utf-8"))
    raw = data["phrases"]
    v5 = lexicon_v5.V5
    active = lexicon_v5.active_phrases()
    print(f"v5 phrases: {len(raw)} lines; exact duplicates {v5.exact_duplicates}, "
          f"after normalizing {v5.normalized_duplicates}; "
          f"{v5.multi_sentence} multi-sentence lines split")
    print(f"unique matchable phrases {len(v5.phrases)}; already in the existing "
          f"lexicon {len(v5.phrases) - len(active)}; truly new {len(active)}")
    print(f"patterns accepted {len(v5.patterns)}/{len(data['patterns'])}; rejected: "
          + "; ".join(f"{k} ({r})" for k, r in v5.rejected_patterns.items()))

    detector = _detector()
    rows = []
    seen = {}
    for item in raw:
        text = item["text"]
        if text not in seen:
            once = hear(detector, text)
            thrice = hear(detector, text, 3) if once is None else once
            seen[text] = (once, thrice)
        once, thrice = seen[text]
        rows.append(dict(
            text=text, lang=item["lang"], severity=item["severity"],
            rule=item["trigger_rule"], category=item["category"],
            once=once, thrice=thrice,
        ))

    def table(title, key):
        print(f"\n{title}            single hearing          3 hearings")
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        for name in sorted(groups, key=str):
            members = groups[name]
            print(f"  {str(name):22s} {pct(sum(bool(r['once']) for r in members), len(members))}"
                  f"   {pct(sum(bool(r['thrice']) for r in members), len(members))}")

    print(f"\nall v5 phrases: single hearing "
          f"{pct(sum(bool(r['once']) for r in rows), len(rows))}, 3 hearings "
          f"{pct(sum(bool(r['thrice']) for r in rows), len(rows))}")
    table("by lang", lambda r: r["lang"])
    table("by severity", lambda r: r["severity"])
    table("by rule", lambda r: r["rule"])
    levels = defaultdict(lambda: defaultdict(int))
    for row in rows:
        levels[row["severity"]][row["once"] or "not sent"] += 1
    print("\nlevel on single hearing, by v5 severity:")
    for severity in sorted(levels):
        print(f"  {severity}: " + ", ".join(f"{k} {v}" for k, v in sorted(levels[severity].items())))

    expected = [r for r in rows if r["rule"] in ("always", "directed") and not r["once"]]
    print(f"\nalways/directed phrases not sent on a single hearing: {len(expected)}")
    for row in expected[: args.show]:
        print(f"    [{row['lang']} {row['rule']}] {row['text']}")

    safe = [s["text"] for s in data["safe_sentences"]]
    safe_alerts = [(t, hear(detector, t)) for t in safe]
    safe_alerts = [(t, lvl) for t, lvl in safe_alerts if lvl]
    print(f"\nv5 safe sentences that alert: {len(safe_alerts)}/{len(safe)}")
    for text, level in safe_alerts:
        print(f"    {level}: {text}")
    everyday = everyday_lists()
    everyday_alerts = [(t, hear(detector, t)) for t in everyday]
    everyday_alerts = [(t, lvl) for t, lvl in everyday_alerts if lvl]
    print(f"everyday sentences (lexicon + tests) that alert: "
          f"{len(everyday_alerts)}/{len(everyday)}")
    for text, level in everyday_alerts:
        print(f"    {level}: {text}")

    if args.json:
        args.json.write_text(json.dumps(
            {"phrases": rows, "safe_alerts": safe_alerts, "everyday_alerts": everyday_alerts},
            ensure_ascii=False, indent=1,
        ), encoding="utf-8")


if __name__ == "__main__":
    main()
