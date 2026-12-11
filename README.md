# EchoSense Edge

EchoSense Edge is the classroom box: a Raspberry Pi 5 with an EMEET USB speakerphone
that listens to classroom speech, transcribes it, and flags possible aggression or
concern (insults, threats, exclusion, self-harm, extortion) in **Bisaya**, Tagalog and
English. Alerts go to the EchoSense backend, where teachers and school admins see them
on the dashboard and mobile app.

The same code runs on a Mac (development and demos) and on the Pi (classroom). Everything
machine-specific comes from `edge.env` or the environment.

## Hosted URLs

| What | URL |
|---|---|
| Landing page + dashboard | https://echosense-frontend.vercel.app |

## Repositories

| Repo | Purpose |
|---|---|
| [`echosense-edge`](https://github.com/itismeJay/echosense-edge) (this repo) | Raspberry Pi box: audio capture, transcription, detection, alert delivery |
| [`echosense-backend`](https://github.com/itismeJay/echosense-backend) | FastAPI API: devices, schools, classrooms, alerts, dictionary |
| [`echosense-frontend`](https://github.com/itismeJay/echosense-frontend) | Web landing page and admin/teacher dashboard (Vercel) |
| [`echosense-mobile`](https://github.com/itismeJay/echosense-mobile) | Mobile app for teachers (alerts and notifications) |

## Hardware

- Raspberry Pi 5
- EMEET USB speakerphone (microphone + speaker; must be connected by USB cable, not Bluetooth)
- USB boot drive (the Pi boots from USB storage)

## How it works

```
Microphone (one shared reader, 16 kHz mono)
  └─ Voice activity detection cuts speech into utterances
       └─ Transcription: ElevenLabs Scribe (Cebuano + key terms)
            · failed clips are queued in memory and retried every 30 s
            · Whisper (faster-whisper, local) takes over only after 30 min of
              ElevenLabs outage, or when no ElevenLabs key is set
       └─ Word matching: Bisaya/Tagalog/English word list + lexicon phrases
            · sound-alike matcher for misheard Bisaya words
            · false-alarm filters (decode quality, repeated words, media audio)
       └─ Meaning check: Claude Haiku labels the utterance (insult, threat,
          banter, ...) to lower joking and catch targeted harm the list misses
       └─ Context that adjusts severity (never opens an alert by itself):
          voice tone (emotion + loudness), laughter, crying, victim reactions
  └─ Incident window → severity LOW/MEDIUM/HIGH → SQLite outbox
       └─ background delivery to the backend (retries while offline)
```

Sounds alone are logged on the box and never sent. Only a monitored word, or a
targeted-harm judgment from the meaning check, opens an alert.

## Features

**Speech and detection**
- ElevenLabs Scribe transcription (language `ceb`, key terms from `lexicon/stt_keyterms.txt`), in-memory retry queue, Whisper fallback after a long outage (`models/` Cebuano fine-tune recommended).
- Bisaya Grade 6 lexicon (`lexicon/bisaya_bullying.yaml`) expanded to ~3,000 phrases (affix variants, passive threats), plus English/Tagalog lists and everyday sentences that must never alert.
- Sound-alike matcher for Whisper mishearings; off when the speech is English.
- False-alarm filters: decode quality, hallucination/repeated words, word confidence, music/TV/radio gate.
- Claude Haiku meaning layer (`ECHOSENSE_SEMANTIC_MODE=off|on_match|all`): banter → LOW, “detected by meaning” alerts for targeted harm, falls back to word list only on timeout.
- Severity rules: threats, self-harm and extortion are always HIGH; repeated insults in 10 min raise the level; distress (a victim's “tama na”, “stop”, crying) raises it.
- Severity context: angry tone (emotion model + loud cue), loud/soft speech relative to the room floor, laughter note, joke/banter cues. These only move the level of an alert a word already opened.
- “Action needed” flag for threats, self-harm, extortion, HIGH slurs or repeated HIGH alerts.
- Review alerts (LOW, `needs_review`) for unconfirmed aimed sound-alike matches.
- Early HIGH send: an alert that would be HIGH whatever Haiku says is sent without waiting.
- 10 s same-terms duplicate guard; 2 s pre-trigger audio, 4.0 s incident window (groups later hits into one alert as updates; the first alert is sent early and does not wait for it), 6 s maximum.

**Delivery and device**
- Schema-v2 alert payloads committed to a SQLite outbox; background delivery with retries and idempotency keys, survives restarts and offline periods.
- Device-key authenticated heartbeat (IP, SSID, MAC, hostname, Wi-Fi status).
- School config sync every 5 minutes (word list, turned-off words, Strict sensitivity), cached for offline starts.
- QR setup: the box waits for a school admin to scan its label, receives its key once and restarts.
- Spoken status prompts (macOS `say`, `espeak-ng` on the Pi) and ACT LED indicator on the Pi.
- Wi-Fi recovery hotspot and local setup portal; Wi-Fi changes from the dashboard.
- Transcripts stay on the box (local logs only when enabled); the backend gets alert evidence.
- Degraded modes: missing YAMNet or emotion model → the box keeps running on text.

## System requirements

| | |
|---|---|
| OS | Raspberry Pi OS Bookworm, 64-bit (macOS for development) |
| Python | 3.11 (`requirements.txt` is pinned for 3.11) |
| Storage | ~2 GB free: venv, models (emotion model ~360 MB, Whisper fine-tune ~240 MB), outbox and logs |
| Internet | Required for ElevenLabs, Claude and the backend; alerts queue in the outbox while offline |

## Setup (Raspberry Pi)

1. OS packages (also installed by `deploy/pi/setup_pi.sh`):

   ```bash
   sudo apt-get install -y python3-venv python3-dev python3-pyaudio portaudio19-dev \
     espeak-ng alsa-utils network-manager avahi-daemon libnss-mdns libsndfile1 rsync
   ```

2. Virtual environment and packages (from the repo root):

   ```bash
   python3 -m venv --system-site-packages echosense-env
   echosense-env/bin/pip install -r requirements.txt
   ```

3. YAMNet model and class map:

   ```bash
   wget -O yamnet_class_map.csv \
     "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
   wget -O yamnet.tflite \
     "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
   ```

   Copy the other untracked files (emotion model, Whisper fine-tune) by hand; `docs/PI_FILES.md` lists them.

4. Settings:

   ```bash
   cp edge.env.example edge.env && chmod 600 edge.env
   ```

   Fill in the values. Main names (full list with one-line purposes in `edge.env.example`):

   | Name | Purpose |
   |---|---|
   | `ECHOSENSE_BACKEND_BASE_URL` | Backend API URL (required) |
   | `ECHOSENSE_IDENTITY_FILE` | identity.json from QR provisioning |
   | `ECHOSENSE_DEVICE_ID` / `ECHOSENSE_DEVICE_KEY` | Manual device credentials (instead of QR) |
   | `ECHOSENSE_PREFERRED_MICROPHONE` | Microphone name to use |
   | `ELEVENLABS_API_KEY` | ElevenLabs transcription |
   | `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` | Claude Haiku meaning check |
   | `ECHOSENSE_WHISPER_MODEL` | Whisper fallback model |
   | `ECHOSENSE_EMOTION_MODEL` | Tone (emotion) model |
   | `ECHOSENSE_DATA_DIR` / `ECHOSENSE_LOG_DIR` | Data and log folders |

   Never commit `edge.env` or share its values.

5. Autostart: `sudo deploy/pi/setup_pi.sh` (idempotent; `--no-start` to skip starting) installs packages, the venv, groups, the Wi-Fi setup service and the `echosense-edge.service` systemd unit. From a Mac, `deploy/pi/push_to_pi.sh [--host user@host] [--identity FILE]` copies the code and runs it on the Pi. Logs: `journalctl -u echosense-edge -f`.

## Box provisioning and QR claim

1. A super admin creates the box (needs `pip install -r tools/requirements-provision.txt`):

   ```bash
   venv/bin/python tools/provision_box.py --backend <BACKEND_URL> --email <ADMIN_EMAIL> --count 1
   ```

   This writes `labels/<device_code>/identity.json` and a printable QR label (`label.png`, `label.pdf`). `--identity PATH` also writes identity.json directly; `--reset <device_code>` re-issues codes.
2. Copy `identity.json` to the box as `data/identity.json` (`chmod 600`), then delete the labels folder after printing.
3. Plug in the box. It says “Waiting to be added to a classroom” and polls the backend.
4. In the dashboard: **Classrooms → room → Add device → Scan QR** (scan the label).
5. The box receives its key once, saves it to `data/device_credentials.json` and restarts into detection.

**Manual alternative:** set `ECHOSENSE_DEVICE_ID` and `ECHOSENSE_DEVICE_KEY` in `edge.env` with a key issued by the dashboard's Advanced flow (no identity file needed).

## Wi-Fi setup on the box

Handled by the separate `echosense-wifi-setup` service (`provisioning/wifi_setup`, NetworkManager):

- On start or connection loss, the box keeps a working connection or tries saved networks.
- If none connects, it starts the hotspot `EchoSense-Setup-XXXX`; join it with a phone and open `http://10.42.0.1` to pick a network (password-protected portal).
- Hotspot and portal passwords are created once by `python -m provisioning.wifi_setup bootstrap` (run by `setup_pi.sh`) for the device setup card.
- Read-only check: `echosense-env/bin/python3 -m provisioning.wifi_setup preflight --interface wlan0`.
- Admins can also add, update, remove or scan Wi-Fi networks from the dashboard; the box polls these commands every 60 s.

Details: `docs/WIFI_PROVISIONING.md`.

## Running locally

```bash
venv/bin/python main.py                # Mac
echosense-env/bin/python3 main.py      # Pi (normally run by systemd)
```

Run from the repo root. `main.py` takes no flags; it reads `edge.env`.
The Mac demo wrappers live outside this repo in `~/echosense-demo` (`edge-local.sh` for a local backend, `edge-live.sh` for the hosted one) and accept:

- `--mic builtin|emeet`
- `--identity <path>` (run as a QR-set-up box)
- `--device <code> --key-file <path>` (run as another registered device)
- `--test-alert` (send one LOW check alert instead of listening)

## Tests

```bash
venv/bin/python -m unittest discover -s tests -t .
```

846 tests (unittest), all passing, 1 skipped (2026-12-09).

## Team

| Name | Role |
|---|---|
| RB Jay Salamanes | System Developer |
| Khirt A. Abapo | Project Manager |
| Dharel Khin C. Melegrito | System Analyst |

BSIT 4B, Institute of Computing, Davao del Norte State College (DNSC).
[TODO: group #, official title, adviser]

## Academic note

EchoSense is an academic capstone project of the Institute of Computing, Davao del Norte
State College (DNSC), 2026. It supports teachers; it does not replace their judgment.
