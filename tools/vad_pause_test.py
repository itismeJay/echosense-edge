"""Does a shorter end-of-speech pause cut words? RealtimeSTT VAD on bench clips.

    venv/bin/python tools/vad_pause_test.py --pause 0.45 --out vad_045.csv
    venv/bin/python tools/vad_pause_test.py --pause 0.30 --out vad_030.csv

Feeds each noise-bench subset clip (clean + every noise type at 10 dB) in real
time into a RealtimeSTT recorder with the live VAD settings
(model/whisper_stt.py) and counts the recordings it makes. The pause is wall
clock, so feeding must be real time. A clip that becomes 2+ recordings at the
shorter pause was cut: a recording stopped while the phrase was still playing
and a new one started for its rest. No transcription is done.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


class NullExecutor:
    def transcribe(self, audio, language=None, use_prompt=True):
        from model.stt_provider import _result
        return _result("", "en", 1.0, {})

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", type=int, default=14)
    args = ap.parse_args()
    import noise_bench as nb
    from RealtimeSTT import AudioToTextRecorder

    events = []
    rec = AudioToTextRecorder(
        transcription_engine="faster_whisper", model="tiny", device="cpu",
        compute_type="int8", spinner=False, use_microphone=False,
        silero_sensitivity=0.6, webrtc_sensitivity=3,
        post_speech_silence_duration=args.pause,
        min_length_of_recording=0.5, min_gap_between_recordings=0.1,
        on_recording_start=lambda: events.append(("start", time.monotonic())),
        on_recording_stop=lambda: events.append(("stop", time.monotonic())),
        transcription_executor=NullExecutor(),
    )
    stop = threading.Event()

    def drain():
        while not stop.is_set():
            try:
                rec.text()
            except Exception:
                time.sleep(0.05)

    threading.Thread(target=drain, daemon=True).start()
    chosen, mixes = nb.plan(args.subset)
    items = []
    for clip in chosen:
        items.append((clip, "clean", nb.read_wav(nb.SPEECH_DIR / clip), np.zeros(nb.SR * 2, np.float32)))
        for m in mixes:
            if m["clip"] == clip and int(m["snr_db"]) == 10:
                mix = nb.BENCH / m["mix"]
                items.append((clip, m["noise_type"], nb.read_wav(mix), nb.read_wav(mix.with_suffix(".warm.wav"))))
    chunk = 512
    rows = []
    for clip, kind, audio, warm in items:
        lead = warm[: nb.SR]             # 1 s of the room before speech
        tail = warm[-nb.SR:]             # 1 s of the room after it
        quiet = np.zeros(nb.SR * 3, np.float32)  # then silence: recording closes
        stream = np.concatenate((lead, audio, tail, quiet))
        speech_start = len(lead) / nb.SR
        speech_end = (len(lead) + len(audio)) / nb.SR
        events.clear()
        t0 = time.monotonic()
        for i in range(0, len(stream), chunk):
            pcm = (np.clip(stream[i:i + chunk], -1, 1) * 32767).astype(np.int16).tobytes()
            rec.feed_audio(pcm, original_sample_rate=nb.SR)
            due = t0 + (i + chunk) / nb.SR
            time.sleep(max(0.0, due - time.monotonic()))
        time.sleep(0.5)
        # A stop while the phrase is still playing, followed by a new start
        # before it ends, splits the phrase in two: a cut.
        stops = [t - t0 for e, t in events if e == "stop"]
        starts = [t - t0 for e, t in events if e == "start"]
        cuts = sum(
            1 for s in stops
            if speech_start < s < speech_end
            and any(s < b < speech_end + args.pause for b in starts)
        )
        rows.append({"clip": clip, "noise": kind, "recordings": len(starts),
                     "cuts": cuts, "speech_s": round(len(audio) / nb.SR, 2)})
        print(rows[-1], flush=True)
    stop.set()
    with open(args.out, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rec.shutdown()


if __name__ == "__main__":
    main()
