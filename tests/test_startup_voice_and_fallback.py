import subprocess
import threading
import unittest
from pathlib import Path

from audio.startup_voice import (
    OFFLINE_TEXT,
    READY_TEXT,
    StartupAnnouncer,
    backend_healthy,
    startup_voice_enabled,
)
from config import select_backend_url

REPO = Path(__file__).resolve().parents[1]


class BackendFallbackTests(unittest.TestCase):
    def test_primary_kept_when_host_resolves(self):
        calls = []
        url = select_backend_url(
            "http://mac.local:8000", "http://10.0.0.5:8000",
            resolve=lambda host, port: calls.append(host), sleep=lambda s: None,
        )
        self.assertEqual(url, "http://mac.local:8000")
        self.assertEqual(calls, ["mac.local"])

    def test_fallback_after_retries_when_unresolved(self):
        sleeps = []

        def fail(host, port):
            raise OSError("no such host")

        url = select_backend_url(
            "http://mac.local:8000", "http://10.0.0.5:8000/",
            resolve=fail, attempts=3, wait=1.5, sleep=sleeps.append,
        )
        self.assertEqual(url, "http://10.0.0.5:8000")
        self.assertEqual(sleeps, [1.5, 1.5])

    def test_no_fallback_means_no_lookup(self):
        def boom(host, port):
            raise AssertionError("must not resolve")

        self.assertEqual(
            select_backend_url("http://mac.local:8000", "", resolve=boom),
            "http://mac.local:8000",
        )


class _Resp:
    def __init__(self, code):
        self.status_code = code


class StartupVoiceTests(unittest.TestCase):
    def test_enabled_default_pi_only_and_env_override(self):
        self.assertTrue(startup_voice_enabled("raspberrypi", {}))
        self.assertFalse(startup_voice_enabled("macos", {}))
        self.assertTrue(startup_voice_enabled("macos", {"ECHOSENSE_STARTUP_VOICE": "true"}))
        self.assertFalse(startup_voice_enabled("raspberrypi", {"ECHOSENSE_STARTUP_VOICE": "off"}))

    def test_backend_healthy(self):
        seen = []
        self.assertTrue(backend_healthy(
            "http://b", get=lambda url, timeout: seen.append(url) or _Resp(200)))
        self.assertEqual(seen, ["http://b/health"])
        self.assertFalse(backend_healthy("http://b", get=lambda url, timeout: _Resp(503)))

        def raise_(url, timeout):
            raise ConnectionError()

        self.assertFalse(backend_healthy("http://b", get=raise_))
        self.assertFalse(backend_healthy("", get=raise_))

    def _announcer(self, backend, mic, now):
        spoken = []
        return StartupAnnouncer(
            speak=spoken.append, backend_ok=lambda: backend[0],
            mic_open=lambda: mic[0], offline_after=60, clock=lambda: now[0],
        ), spoken

    def test_ready_needs_backend_and_mic(self):
        backend, mic, now = [True], [False], [0.0]
        ann, spoken = self._announcer(backend, mic, now)
        self.assertFalse(ann.step(0.0))
        mic[0] = True
        self.assertTrue(ann.step(0.0))
        self.assertEqual(spoken, [READY_TEXT])

    def test_offline_once_then_ready_on_recovery(self):
        backend, mic, now = [False], [True], [10.0]
        ann, spoken = self._announcer(backend, mic, now)
        self.assertFalse(ann.step(0.0))
        self.assertEqual(spoken, [])
        now[0] = 61.0
        ann.step(0.0)
        now[0] = 90.0
        ann.step(0.0)
        self.assertEqual(spoken, [OFFLINE_TEXT])
        backend[0] = True
        self.assertTrue(ann.step(0.0))
        self.assertEqual(spoken, [OFFLINE_TEXT, READY_TEXT])

    def test_speak_failure_does_not_raise_and_stop_event_ends_run(self):
        def bad(text):
            raise OSError("no espeak")

        stop = threading.Event()
        stop.set()
        ann = StartupAnnouncer(speak=bad, backend_ok=lambda: True,
                               mic_open=lambda: True, stop_event=stop)
        self.assertTrue(ann.step(0.0))
        StartupAnnouncer(speak=bad, backend_ok=lambda: False,
                         mic_open=lambda: False, stop_event=stop).run()


class PiDeployFilesTests(unittest.TestCase):
    def test_scripts_parse(self):
        for name in ("setup_pi.sh", "push_to_pi.sh"):
            result = subprocess.run(["bash", "-n", str(REPO / "deploy/pi" / name)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_service_uses_emeet_voice_and_env_file(self):
        unit = (REPO / "deploy/pi/echosense-edge.service").read_text()
        self.assertIn("Environment=ECHOSENSE_PREFERRED_MICROPHONE=EMEET", unit)
        self.assertIn("Environment=ECHOSENSE_STARTUP_VOICE=true", unit)
        self.assertIn("ECHOSENSE_ENV_FILE=", unit)
        self.assertIn("Conflicts=echosense.service", unit)
        self.assertIn("KillMode=control-group", unit)

    def test_push_never_prints_or_copies_edge_env_insecurely(self):
        script = (REPO / "deploy/pi/push_to_pi.sh").read_text()
        self.assertNotIn("cat edge.env", script)
        self.assertIn("--exclude 'edge.env'", script)
        self.assertIn("--chmod=F600", script)


if __name__ == "__main__":
    unittest.main()
