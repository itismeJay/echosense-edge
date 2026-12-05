"""Speech-end -> alert-queued latency on recorded clips, with live timing.

    venv/bin/python tools/latency_bench.py run --out before.csv [--reps 2]
    venv/bin/python tools/latency_bench.py summary before.csv after.csv

Each clip goes through the live threads, uncached: HybridTranscriptionExecutor
(real ElevenLabs Scribe + tone in parallel) -> whisper_stt._on_text ->
TextDetectorWorker (real Haiku call) -> EventCoordinator ticked every 0.1 s
like runtime.run(). The clock starts when the clip is handed to STT, which is
where [LATENCY] speech_end is marked (after the VAD's end-of-speech pause).
It stops when the incident is queued in the outbox (runtime._finalize);
delivery (one HTTPS POST, the worker is woken on enqueue) is not included.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

THREATS = ("patyon_tika", "bunalan_tika", "sumbagon_tika", "sipaon_tika",
           "papatayin_kita", "magpakamatay_ka", "hulata_ko_sa_gawas")
INSULTS = ("animal_ka", "atay_ka", "buang_ka", "yawa_ka", "pangit_ka", "bogo_ka",
           "abnoy_ka", "gago_ka", "baboy_ka", "bobo_ka")


def clips():
    from noise_bench import SPEECH_DIR
    out = []
    for kind, ids in (("threat", THREATS), ("insult", INSULTS)):
        for pid in ids:
            for p in sorted(SPEECH_DIR.glob(f"{pid}__*.wav")):
                out.append((kind, p))
    return out


def run_one(bench, tone, audio):
    from audio.audio_event import AudioEvent
    from detection.coordinator import EventCoordinator
    from detection.semantic import SemanticAnalyzer
    from detection.text_detector import TextDetector, TextDetectorWorker

    cfg = bench.cfg
    done = threading.Event()
    got = {}

    def finalizer(inc):
        got.setdefault("t", time.monotonic())
        got.setdefault("inc", inc)
        done.set()
        return True

    coord = EventCoordinator(config=cfg, finalizer=finalizer)
    detector = TextDetector(
        history_size=cfg.evidence_history_size, semantic_gate=bench.gate,
        semantic_analyzer=SemanticAnalyzer(classifier=None, enabled=False))
    from config import SEND_HIGH_BEFORE_SEMANTIC
    worker = TextDetectorWorker(
        detector, bench.ws.consume_transcription_result, coord.submit_text,
        early_check=coord.high_whatever_claude_says if SEND_HIGH_BEFORE_SEMANTIC else None,
        arrival_consumer=coord.note_text_arrival)
    stop = threading.Event()

    def ticker():
        while not stop.wait(0.1):
            coord.tick()

    with bench.quiet():
        worker.start()
        tick = threading.Thread(target=ticker, daemon=True)
        tick.start()
        t0 = time.monotonic()
        executor = bench.Hybrid(bench.whisper, bench.settings, client=bench.stt, tone_analyzer=tone)
        result = executor.transcribe(audio)
        t_stt = time.monotonic()
        event = AudioEvent.from_float32_samples(audio, sample_rate=16000)
        bench.ws._on_text(result.text, result.info.language,
                          result.info.language_probability, event, result.metadata)
        done.wait(8.0)
        stop.set()
        tick.join()
        worker.stop()
        coord.shutdown()
    inc = got.get("inc")
    sup = inc.supporting_evidence if inc else ()
    return {
        "transcript": result.text,
        "stt_ms": round((t_stt - t0) * 1000),
        "queued_ms": round((got["t"] - t0) * 1000) if inc else "",
        "severity": inc.severity if inc else "",
        "sent_early": bool(inc and "semantic_pending:sent_before_ai_check" in sup),
        "semantic": next((s.split(":", 1)[1] for s in sup if s.startswith("semantic_label:")), ""),
    }


def cmd_run(args):
    import noise_bench as nb
    bench = nb.Bench()
    bench.stt = bench.stt.client          # real Scribe timing, no cache
    bench.gate.client = bench.gate.client.client  # real Haiku timing, no cache
    rows = []
    for rep in range(args.reps):
        tone = bench.tone_analyzer()
        for kind, path in clips():
            r = run_one(bench, tone, nb.read_wav(path))
            rows.append({"rep": rep, "kind": kind, "clip": path.name, **r})
            print(f"{kind:6} {path.name:28} stt={r['stt_ms']:>5} queued={r['queued_ms']!s:>5} "
                  f"{r['severity']:6} early={r['sent_early']} sem={r['semantic']} | {r['transcript']}",
                  flush=True)
    with open(args.out, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(args.out)
    bench.gate.shutdown()
    bench.whisper.close()


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    for kind in ("threat", "insult"):
        vals = [int(r["queued_ms"]) for r in rows if r["kind"] == kind and r["queued_ms"]]
        stt = [int(r["stt_ms"]) for r in rows if r["kind"] == kind]
        if vals:
            print(f"{path} {kind}: n={len(vals)} median={statistics.median(vals):.0f} "
                  f"worst={max(vals)} ms (stt median={statistics.median(stt):.0f})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--out", required=True)
    rp.add_argument("--reps", type=int, default=1)
    cp = sub.add_parser("summary")
    cp.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    else:
        for p in args.paths:
            summarize(p)


if __name__ == "__main__":
    main()
