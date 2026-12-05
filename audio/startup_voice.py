"""Spoken startup status for a screenless box (Pi).

"EchoSense ready" once the backend answers /health AND the microphone is open.
"EchoSense offline, alerts will be sent later" once, if the backend is still
unreachable after OFFLINE_AFTER seconds; "ready" still follows if it recovers.
ECHOSENSE_STARTUP_VOICE=true|false (default: on for the Pi only).
"""

import os
import threading
import time

READY_TEXT = "EchoSense ready"
OFFLINE_TEXT = "EchoSense offline, alerts will be sent later"


def startup_voice_enabled(platform, environ=None):
    value = (environ if environ is not None else os.environ).get("ECHOSENSE_STARTUP_VOICE", "")
    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return platform == "raspberrypi"


def backend_healthy(api_url, get=None, timeout=4):
    if not api_url:
        return False
    if get is None:
        import requests
        get = requests.get
    try:
        return get(f"{api_url}/health", timeout=timeout).status_code == 200
    except Exception:
        return False


class StartupAnnouncer:
    def __init__(self, speak, backend_ok, mic_open, offline_after=60.0,
                 poll_seconds=3.0, clock=time.monotonic, stop_event=None):
        self.speak = speak
        self.backend_ok = backend_ok
        self.mic_open = mic_open
        self.offline_after = offline_after
        self.poll_seconds = poll_seconds
        self.clock = clock
        self.stop_event = stop_event or threading.Event()
        self.said = []

    def _say(self, text):
        self.said.append(text)
        try:
            self.speak(text)
        except Exception as exc:
            print(f"[VOICE] speak_failed={type(exc).__name__}")

    def step(self, started_at):
        """One check; returns True when finished (ready was spoken)."""
        backend = self.backend_ok()
        if backend and self.mic_open():
            self._say(READY_TEXT)
            return True
        if (not backend and OFFLINE_TEXT not in self.said
                and self.clock() - started_at >= self.offline_after):
            self._say(OFFLINE_TEXT)
        return False

    def run(self):
        started_at = self.clock()
        while not self.stop_event.is_set():
            if self.step(started_at):
                return
            self.stop_event.wait(self.poll_seconds)

    def start(self):
        thread = threading.Thread(target=self.run, name="startup-voice", daemon=True)
        thread.start()
        return thread
