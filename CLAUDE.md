# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## One codebase for Mac and Pi

The same commit runs on a Mac (development and demos) and on the Raspberry Pi (classroom). Never keep a separate copy per machine and never hard-code machine paths. Everything machine-specific (backend URL, device ID and key, microphone, model paths, data and log folders, network interface, hostname) comes from `edge.env` in the repo root or from the environment. `edge.env.example` documents each setting for both machines.

- `config.py` loads `edge.env` at import (`ECHOSENSE_ENV_FILE` picks another file, an empty value disables loading). Variables already exported by the shell, the demo scripts or systemd's `EnvironmentFile` always win.
- Relative paths resolve against the repo root, so the repo can live anywhere.
- `PLATFORM` is auto-detected (`macos`, `raspberrypi`, `linux`; `ECHOSENSE_PLATFORM` overrides). Pi-only features degrade to no-ops elsewhere: the ACT LED (`audio/led_indicator.py`) and the SSID lookup.
- `edge.env` holds the device key: it is gitignored, must never be committed or printed.

## Environment setup (first-time only)

From the repo root:

```bash
# Mac: Homebrew python@3.11 and portaudio. Venv folder: venv/
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt

# Pi: sudo apt-get install -y python3-pyaudio. Venv folder: echosense-env/
python3 -m venv --system-site-packages echosense-env
echosense-env/bin/pip install -r requirements.txt

# YAMNet model and class map (~4 MB total, both machines)
wget -O yamnet_class_map.csv \
  "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
wget -O yamnet.tflite \
  "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"

cp edge.env.example edge.env && chmod 600 edge.env   # then fill in the device ID/key
```

The Whisper fallback model (`ECHOSENSE_WHISPER_MODEL`, default `base`) is fetched by faster-whisper into the Hugging Face cache on first run. The emotion model (`models/emotion2vec_plus_base.onnx`, made by `tools/export_emotion2vec.py`) is copied by hand; `docs/PI_FILES.md` lists every untracked file. Model files, venvs, `edge.env`, `data/` and `logs/` are gitignored.

## Running the system

- Pi-only files that are not in git (models, `edge.env` keys) are listed in `docs/PI_FILES.md`.
- Entry point: `venv/bin/python main.py` on the Mac, `echosense-env/bin/python3 main.py` on the Pi (systemd `echosense.service`, drop-ins in `deploy/`). Run from the repo root; the imports expect it as the CWD.
- Mac demo wrappers live outside the repo in `~/echosense-demo`: `edge-local.sh` (backend `http://localhost:8000`) and `edge-live.sh` (Render). Options: `--mic builtin|emeet`, `--device <code> --key-file <path>`, `--identity <path>` (a QR-set-up box), `--test-alert`.
- QR setup: `provisioning/identity.py` resolves credentials (identity.json + the key saved at activation, else `ECHOSENSE_DEVICE_ID/KEY`); `main.py` runs `provisioning/activation.py` (polls `/devices/activate`, speaks status) before the runtime and restarts itself once the key is saved. `tools/provision_box.py` (super admin) makes boxes, identity files and QR labels (needs `tools/requirements-provision.txt`).
- Tests: `venv/bin/python -m unittest discover -s tests -t .` (unittest, no pytest). There is no build step and no linter.
- `test_backend.py` contacts the configured backend; `test_tone.py` is a standalone synthetic-audio check.

## Pipeline architecture

Detection is the event-driven "AFTER" runtime started by `runtime.py` (details in `docs/after_detection_architecture.md`):

```
PyAudioSharedSource (the only mic reader, float32 16 kHz mono)
   ├─► RealtimeSTT (VAD) ─► HybridTranscriptionExecutor
   │      ElevenLabs scribe_v3 (ceb + keyterms) primary, Whisper fallback
   │      in parallel: tone = emotion2vec + YAMNet shout/laughter + RMS
   │                         ─► TextDetector (lexicon) ─► Haiku classifier ─┐
   ├─► YAMNet + tone (AcousticDetector, noise floor) ─────────────────────┤
   └─► incident context audio ────────────────────────────────────────────┤
                                                                          ▼
           EventCoordinator (incident window, fusion, tone vote, semantic rules, severity)
                                                                          ▼
           SQLite outbox ─► background delivery to {API_URL}/alerts/
```

Non-obvious behaviors that span multiple files:

- **Bisaya first.** The deployment school speaks Bisaya. Choose models, settings and word-list work by Bisaya recall (`tools/evaluate_testset.py --report` ranks that way); English/Tagalog terms stay in the lists but are not optimized.
- **Speech recognition: ElevenLabs primary, Whisper fallback, never Vosk.** `model/stt_provider.py` sends every utterance to ElevenLabs Scribe (`scribe_v3`, language `ceb`, keyterms from `lexicon/stt_keyterms.txt`, `ELEVENLABS_API_KEY`). A failure queues the clip in RAM (`RetryQueue`, retried every 30 s, lost on restart); Whisper takes over only after 30 min of continuous failure (`ECHOSENSE_ELEVENLABS_OUTAGE_MINUTES`) or for a clip ElevenLabs rejects 3 times. Without the key the box runs Whisper only. `model/whisper_stt.py` feeds RealtimeSTT (`use_microphone=False`) from the shared source. `ECHOSENSE_WHISPER_LANGUAGE` defaults to `tl` (Whisper has no Cebuano; forced Tagalog beat `auto` on Bisaya). The recommended model is the Cebuano fine-tune in `models/sapinsapin_whisper-small-pld-ceb-ct2-int8` (gitignored, copy it to the Pi). For the Whisper fallback, `detection/soundalike.py` repairs its Bisaya mishearings and re-joins "ka ayo" into "kaayo" before matching. Sound-alike matching never builds a term of 4 letters or fewer by joining/re-splitting words, never joins across English function words ("cut to" is never "kuto"), and is off when ElevenLabs detects English (spelling variants and exact words only); ElevenLabs' detected language stays on the transcript. A match only the sound-alike matcher found opens an alert only if Haiku, when it answered, says insult/threat/exclusion ≥ 0.6. Whisper runs with `initial_prompt=None`: prompting with the monitored terms made Whisper hallucinate them. `model/vosk_detect.py` is legacy, unused at runtime, and loads both Vosk models at import, so never import it.
- **Noise suppression (A2)** (`audio/noise_suppression.py`, `ECHOSENSE_NOISE_SUPPRESSION=off|noisereduce|rnnoise`, default off): cleans only the copy `HybridTranscriptionExecutor` sends to ElevenLabs/Whisper; tone, YAMNet, room floor and the retry queue keep the raw clip. Off because it did not help on the noise bench (2026-12-02). Separately, `RealtimeSTTFeedWorker` still runs the older streaming `NoiseReducer` on every frame before VAD, so the utterance clip (and the tone analyzer) is already denoised live; the bench (`ECHOSENSE_BENCH_FEED_REDUCER=1`) shows it costs catch and severity accuracy. `ECHOSENSE_LIVE_DENOISE=on|off` (default on, unchanged) switches it for a live test.
- **Tone vote** (`model/emotion_recognizer.py` + `detection/tone_vote.py`): emotion2vec_plus_base (onnxruntime) runs on each utterance clip in parallel with the STT request. `angry_tone` = emotion2vec angry ≥ threshold AND a loud cue (YAMNet shout/yell, speech RMS ≥ ratio × rolling baseline, or an ElevenLabs shout tag); emotion alone never counts. Laughter = YAMNet laughter classes or an ElevenLabs laugh tag. Tone never opens an alert; it only raises the severity of a word that did (`ECHOSENSE_TONE_*`). **Loudness (A6, `detection/context_adjust.py`):** speech dB above the room floor (`RoomFloor` in the tone analyzer) plus the usual-speech ratio: loud insult +1 "said loudly", soft −1 (min LOW) "said softly"; threats/self-harm/extortion, slurs, review and held matches untouched; not applied twice with angry tone (`ECHOSENSE_LOUDNESS_SEVERITY`, `ECHOSENSE_LOUD_*`/`SOFT_*`). **Playful vs real (A5, same module, `ECHOSENSE_PLAYFUL_DISTRESS`):** Haiku's banter label lowers (existing rule), and so do text banter cues in the utterance (joke/biro lang, char/charot/chos, dula2 lang, kidding, jk; bare haha/lol is not a cue: −1 min LOW "possibly a game — check", works with Haiku off; not with a harmful Haiku label ≥0.6, angry+aimed, or after Haiku's banter rule); audio laughter never lowers, it adds "laughter heard — check if game or mocking"; reaction in another utterance (stop/ayaw alone/tama na/hunong/undang/tigil na), crying, or another aimed insult in the incident (unaimed repeats stay LOW) → +1; distress wins; loudness + A5 ≤ one level total (the existing distress bump counts). The existing banter → LOW rule is unchanged.
- **Claude semantic layer** (`detection/llm_semantic.py`, `ECHOSENSE_SEMANTIC_MODE=off|on_match|all`, default all): Haiku 5.5 labels each utterance (insult/threat/exclusion/shaming/banter/friendly_slang/...) via `ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`, 4 s deadline, else lexicon-only. Fusion (`apply_semantic_rules` in `fusion.py`): threats, self-harm and extortion are HIGH from the word list (also when Haiku times out or is unavailable) or from a Haiku threat label ≥0.75 (never LOW); a lexicon threat drops to MEDIUM only for quoting/banter ≥0.9 with a game/story word, word + banter ≥0.8 → LOW (never dropped) unless angry tone + targeted (stays HIGH, "angry insult (AI suggested joking — check)"), no word + targeted harm ≥0.85 → alert "detected by meaning", distress → +1 only with a reaction in a different utterance ("tama na", "ayaw na", "stop", "huwag", crying tag/YAMNet crying after; never inferred from the threat itself), the same insult family (lexicon root/canonical term; by-meaning: same sentence) 3× in 10 min → +1. Flags travel in `severity_evidence.supporting_evidence` (`semantic_*`). Eval: `tools/evaluate_semantic_llm.py`.
- **Word-gated alerts:** apart from "detected by meaning" above, only a monitored word opens an incident. Sound alone is logged locally and never sent. Acoustic evidence (YAMNet exact-label allowlist plus the tone rule, judged against an adaptive noise floor) can only change severity when it is time-linked to the text.
- **Bisaya Grade 6 lexicon:** `lexicon/bisaya_bullying.yaml` (category → root → patterns, hand-written idioms, and everyday sentences that must never alert) is expanded by `detection/lexicon.py` into ~3,000 phrases (affix variants, passive threats, slur/extortion = HIGH, pushy requests = MEDIUM) and merged into the lists below. Pattern variants match exactly (spelling folded, never fuzzy). `tests/test_lexicon.py` checks every phrase and every everyday sentence; `tools/export_lexicon.py` writes the teacher review CSV.
- **Monitored terms:** `model/blacklist.py` holds the local English/Filipino/Bisaya lists. `model/monitored_terms.py` holds the synchronized list.
- **School config:** `model/school_config.py` fetches `/devices/me/config` at startup and every 300 s (`[SCHOOL_CONFIG] applied ...`) and caches it in `data/school_config.<hash>.json` (one file per backend URL and device), so an offline start uses the last known config. It sets the word list (global words minus the school's turned-off ones, plus the school's own words, sent as text without a `term_id`) and `detection/school_policy.py`: turned-off words are dropped in `check_transcript` even when the built-in lists hold them (with any shorter built-in word inside a turned-off phrase that was said), and Strict sensitivity lifts the descriptive-untargeted gate (`fusion.py`), the bare-ambiguous-word rule (`text_context.py`) and allows a second differing sound on single words of 7+ letters (`soundalike.py`; phrases keep the normal rule). A 404 (older backend) or 409 (device has no school) falls back to the `/dictionary/` sync with normal rules. Strict alerts on some of the lexicon's everyday sentences (normal: 0).
- **False-alarm filters** (`detection/false_alarm_filters.py`): decode-quality gate, hallucination and repeated-word checks, word-probability filter and a media-audio gate, each tunable or switchable through `ECHOSENSE_FILTER_*`.
- **Media gate and review alerts:** a word heard over Music/TV/Radio is dropped only after Haiku answers, and only when nothing aims it (ka/mo/nimo/imo/you/ikaw/kamo/tika/taka) and Haiku does not say insult/threat ≥ 0.6. Otherwise it alerts, one level lower unless aimed. An aimed sound-alike match that Haiku does not confirm is sent as a LOW review alert: `needs_review:true` in `severity_evidence.supporting_evidence` (dashboard, no push). A top-level `needs_review: true` is sent only with `ECHOSENSE_ALERT_NEEDS_REVIEW_FIELD=true`, because the backend's `AlertCreate` forbids unknown fields. These are off by default (they did not help on the noise bench): `ECHOSENSE_NOISY_SNR_DB` (noisy + unaimed + unconfirmed → review) and `ECHOSENSE_STT_SECOND_TRY` (Whisper when Scribe returns empty). Bench: `tools/noise_bench.py` (`run --subset 14 --cache-only`, `compare`).
- **Incident timing** (`config.py` `DetectionRuntimeConfig`): 2 s pre-trigger, 4.0 s incident window at runtime (`ECHOSENSE_INCIDENT_WINDOW_SECONDS`; the `DetectionRuntimeConfig` default stays 1.5 s for unit tests), 1.5 s extension per later hit, 6 s hard maximum. With early alert on, the window does not delay the first alert; it only decides which later hits join it as updates (1.5 s split "buang ka" … 1 s … "bogo ka" into two alerts: the second transcript arrives ~2.4 s after the first). There is no global cooldown, only a 10 s same-terms duplicate guard. The window starts when the transcript arrives (`TextDetectorWorker` → `EventCoordinator.note_text_arrival`) and runs alongside the Haiku call; it closes at the later of window end and the answers for utterances that arrived inside it (capped by the 6 s max). Reaction utterances ("tama na", stop, crying) are recorded at arrival from text alone and count toward distress without entering the payload. An utterance that fuses to HIGH under every answer Haiku could give (`TextDetector.try_early` + `EventCoordinator.high_whatever_claude_says`: threats/self-harm/extortion without game/story words) is sent without waiting for Haiku, unless an earlier utterance is still waiting (`ECHOSENSE_SEND_HIGH_BEFORE_SEMANTIC`, default on). Its payload carries `semantic_pending:sent_before_ai_check`, and the late answer is only logged, because the backend has no alert-update call. **Early alert** (`ECHOSENSE_EARLY_ALERT`, default on; `DetectionRuntimeConfig.early_alert` defaults off for tests): the alert is sent as soon as the first hit is decided (`EventCoordinator._emit_locked`); the incident stays open and later hits, reactions or a higher level go out as `AlertUpdate`s via `POST /alerts/{event_id}/update` (backend `AlertIncidentUpdate`, extra fields forbidden: `added_terms` matched-term objects, `added_evidence` [], `occurrence_count`, `observed_at`, `severity` only if higher, `reason` = summary; `Update-Id` header = update_id, also `Idempotency-Key`/`X-EchoSense-Update-Id`), queued in the same outbox (`kind='update'`) and sent only after their alert is delivered, in order. Backend route: echosense-backend `fix/incident-updates` (migration 0031). The runtime loop sleeps until the next close (`wait_until_due`) instead of a 0.1 s tick. Haiku answers with the teacher-facing `reason` (default; `ECHOSENSE_SEMANTIC_REASON=off` asks for minimal JSON, max_tokens 64, ~100 ms faster); the system prompt is prompt-cached (~4.5k tokens). Latency: `tools/latency_bench.py`; end-of-speech pause 0.30 s (`ECHOSENSE_VAD_END_PAUSE_S`, `tools/vad_pause_test.py`); realtime Scribe: `tools/scribe_realtime_probe.py` (it allows only 100 keyterms and glued Bisaya words, 39/54 vs 48/54, so it is not used).
- **Severity** (`detection/severity.py`, rules in `docs/SEVERITY_RULES.md`): LOW/MEDIUM/HIGH internally, lowercased only when building the payload.
- **Action needed (A8)** (`detection/action_needed.py`, set in `EventCoordinator._finalize_locked`): threat/self-harm/extortion, HIGH slur, or 2+ HIGH from this box within `ECHOSENSE_ACTION_REPEAT_WINDOW_MIN` (10) → `action_needed:true` + `action_needed_reason:...` in supporting_evidence (first, so never summarized away); never on needs_review, never changes send/level. Top-level `action_needed`/`action_needed_reason` only with `ECHOSENSE_ALERT_ACTION_NEEDED_FIELD=true` (backend `AlertCreate` forbids them today).
- **Alert payload** (`sender/payload_v2.py`, `sender/delivery.py`): a strict schema-v2 body is committed to the SQLite outbox before background delivery. Building never drops an alert for size: evidence lists over 50 entries are summarized (flags and the first value per key kept, plus an `omitted_evidence:N (...)` entry), long entries are truncated; validating a finished body stays strict. Retries reuse its UUID as `Idempotency-Key`. The backend derives classroom and school from the authenticated device headers.

## Configuration caveats (`config.py`)

- `ECHOSENSE_BACKEND_BASE_URL` is required and has no implicit production fallback.
- Microphone selection is a case-insensitive exact, then substring, then all-words match on `ECHOSENSE_PREFERRED_MICROPHONE` (default `EMEET M0 Plus`). Strict mode (default) refuses to start if it is missing. An EMEET name always takes the USB twin (ALSA `(hw:` card, "USB" in the name, or 2 input channels) and never the same-named 1-channel Bluetooth HFP device; if only the Bluetooth one exists the runtime fails with "connect it with the USB cable". `[AUDIO_SOURCE] started` logs the device, channels and rates.
- `LOCATION` is a deprecated compatibility constant and is not sent in schema-v2.
- Detection thresholds live in `detection/thresholds.py` and `DetectionRuntimeConfig`. The old duplicates in `config.py` were removed.

## Known landmines

- YAMNet needs a non-empty 3-column class map (`index,mid,display_name`, ~14 KB). If the model or map is missing or empty, `load_yamnet_bundle` logs `yamnet_available=false` and the runtime continues text-only (degraded mode) instead of crashing.
- After SIGTERM the runtime logs `[RUNTIME] stopped cleanup_errors=0`, but the process can linger because of RealtimeSTT's child processes. Check for leftover `main.py` and `multiprocessing` processes before starting another instance.
- Vosk zips or model folders may still sit in an old checkout. They are install artifacts and are never committed.
