"""Realtime Scribe (WebSocket) vs batch Scribe: latency after speech end + words.

    venv/bin/python tools/scribe_realtime_probe.py [--model scribe_v3_live] [--out probe.csv]

For each near-mic bullying clip of ~/echosense-testset: streams it in real time
to wss://api.elevenlabs.io/v1/speech-to-text/realtime (language ceb, the same
keyterms, manual commit at the end of the clip), timing commit ->
committed transcript; then sends the same clip to the batch endpoint the box
uses (model_id scribe_v3), timing the POST. "hit" = the phrase's reference
words appear in the transcript (spelling folded). Uses ELEVENLABS_API_KEY.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

WS_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"


def fold(text):
    return re.sub(r"[^a-z ]", "", text.lower().replace("'", "")).split()


def hit(reference, transcript):
    ref, got = fold(reference), " ".join(fold(transcript))
    return " ".join(ref) in got


def realtime(api_key, model, keyterms, audio, sr=16000):
    import numpy as np
    import websocket

    params = [("model_id", model), ("language_code", "ceb"),
              ("audio_format", "pcm_16000"), ("commit_strategy", "manual")]
    params += [("keyterms", k) for k in keyterms]
    ws = websocket.create_connection(f"{WS_URL}?{urlencode(params)}",
                                     header=[f"xi-api-key: {api_key}"], timeout=15)
    try:
        first = json.loads(ws.recv())
        if first.get("message_type") != "session_started":
            raise RuntimeError(f"no session: {first}")
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        step = sr // 10 * 2  # 100 ms chunks, real time
        t0 = time.monotonic()
        for n, i in enumerate(range(0, len(pcm), step)):
            ws.send(json.dumps({"message_type": "input_audio_chunk",
                                "audio_base_64": base64.b64encode(pcm[i:i + step]).decode(),
                                "commit": False, "sample_rate": sr}))
            time.sleep(max(0.0, t0 + (n + 1) * 0.1 - time.monotonic()))
        t_commit = time.monotonic()
        ws.send(json.dumps({"message_type": "input_audio_chunk", "audio_base_64": "",
                            "commit": True, "sample_rate": sr}))
        while True:
            msg = json.loads(ws.recv())
            kind = msg.get("message_type")
            if kind == "committed_transcript":
                return msg.get("text", ""), round((time.monotonic() - t_commit) * 1000)
            if "error" in str(kind) or msg.get("error"):
                raise RuntimeError(str(msg)[:200])
    finally:
        ws.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="scribe_v3_live")
    ap.add_argument("--out", default="scribe_realtime_probe.csv")
    ap.add_argument("--keyterms", type=int, default=100,
                    help="realtime accepts at most 100 keyterms (batch: all)")
    args = ap.parse_args()
    import config  # noqa: F401  loads edge.env
    import noise_bench as nb
    from model.stt_provider import ElevenLabsClient, STTSettings, load_keyterms

    settings = STTSettings.from_environment()
    keyterms = load_keyterms()
    batch = ElevenLabsClient(settings, keyterms)
    lab = nb.labels()
    rows = []
    for path in sorted(nb.SPEECH_DIR.glob("*__near.wav")):
        meta = lab.get(path.stem.split("__")[0])
        if not meta or meta["label"] != "bullying":
            continue
        audio = nb.read_wav(path)
        try:
            rt_text, rt_ms = realtime(settings.api_key, args.model,
                                      keyterms[:args.keyterms], audio)
        except Exception as exc:
            rt_text, rt_ms = f"ERROR {exc}", ""
        t = time.monotonic()
        b_text, _lang = batch.transcribe(audio)
        b_ms = round((time.monotonic() - t) * 1000)
        row = {"clip": path.name, "reference": meta["text"],
               "realtime_ms": rt_ms, "batch_ms": b_ms,
               "realtime_hit": hit(meta["text"], rt_text), "batch_hit": hit(meta["text"], b_text),
               "realtime_text": rt_text, "batch_text": b_text}
        rows.append(row)
        print(row, flush=True)
    with open(args.out, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rt = [r["realtime_ms"] for r in rows if r["realtime_ms"] != ""]
    bt = [r["batch_ms"] for r in rows]
    print(f"realtime after-commit median={statistics.median(rt) if rt else '-'} worst={max(rt) if rt else '-'} ms "
          f"hits={sum(r['realtime_hit'] for r in rows)}/{len(rows)}")
    print(f"batch POST          median={statistics.median(bt)} worst={max(bt)} ms "
          f"hits={sum(r['batch_hit'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
