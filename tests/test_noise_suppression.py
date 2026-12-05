import contextlib
import io
import importlib.util
import unittest

import numpy as np

from audio.noise_suppression import NoiseSuppressor, method_from_environment
from model.stt_provider import HybridTranscriptionExecutor, STTSettings


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def noisy_tone(seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    rng = np.random.default_rng(0)
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


class MethodTests(unittest.TestCase):
    def test_default_off(self):
        self.assertEqual(method_from_environment({}), "off")
        self.assertEqual(method_from_environment({"ECHOSENSE_NOISE_SUPPRESSION": "false"}), "off")

    def test_known_and_unknown(self):
        self.assertEqual(method_from_environment({"ECHOSENSE_NOISE_SUPPRESSION": "RNNoise"}), "rnnoise")
        self.assertEqual(quiet(method_from_environment, {"ECHOSENSE_NOISE_SUPPRESSION": "deepfilter"}), "off")

    def test_off_returns_input_object(self):
        x = noisy_tone()
        self.assertIs(NoiseSuppressor("off")(x), x)

    def test_failure_returns_raw(self):
        s = NoiseSuppressor("off")
        s._impl = lambda a, sr: 1 / 0
        x = noisy_tone()
        self.assertIs(quiet(s, x), x)

    def test_noisereduce_keeps_length(self):
        x = noisy_tone()
        y = quiet(NoiseSuppressor, "noisereduce")(x)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, np.float32)

    @unittest.skipIf(importlib.util.find_spec("pyrnnoise") is None, "pyrnnoise not installed")
    def test_rnnoise_keeps_length(self):
        x = noisy_tone(0.73)
        s = quiet(NoiseSuppressor, "rnnoise")
        self.assertEqual(s.method, "rnnoise")
        y = s(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y)))


class Recorder:
    def __init__(self):
        self.audio = None

    def transcribe_detailed(self, audio, sample_rate=16000):
        self.audio = audio
        return "ok", "ceb", []


class Tone:
    def __init__(self):
        self.audio = None

    def start(self, audio, sample_rate, event_id="unavailable"):
        self.audio = audio
        return None

    def collect(self, future):
        return None


class ExecutorTests(unittest.TestCase):
    def test_stt_gets_cleaned_copy_tone_gets_raw(self):
        client, tone = Recorder(), Tone()
        marker = lambda a, sr=16000: a * 0.5
        executor = HybridTranscriptionExecutor(
            None, STTSettings(provider="elevenlabs", api_key="k"), client=client,
            tone_analyzer=tone, noise_suppressor=marker)
        x = noisy_tone()
        quiet(executor.transcribe, x)
        self.assertIs(tone.audio, x)
        np.testing.assert_allclose(client.audio, x * 0.5)
        self.assertIs(executor.last_audio, x)


class LiveDenoiseSwitchTests(unittest.TestCase):
    def test_default_on_and_off(self):
        from model.whisper_stt import live_denoise_enabled
        self.assertTrue(quiet(live_denoise_enabled, {}))
        self.assertTrue(quiet(live_denoise_enabled, {"ECHOSENSE_LIVE_DENOISE": "on"}))
        self.assertFalse(quiet(live_denoise_enabled, {"ECHOSENSE_LIVE_DENOISE": "off"}))
        self.assertFalse(quiet(live_denoise_enabled, {"ECHOSENSE_LIVE_DENOISE": "OFF"}))

    def test_off_passes_frames_through(self):
        from model.whisper_stt import NoiseReducer
        x = noisy_tone(0.1)
        blocks = NoiseReducer(enabled=False).process(x)
        self.assertEqual(len(blocks), 1)
        np.testing.assert_array_equal(blocks[0], x)


if __name__ == "__main__":
    unittest.main()
