"""Optional noise suppression of each utterance clip before speech-to-text.

``ECHOSENSE_NOISE_SUPPRESSION`` = ``off`` (default) | ``noisereduce`` | ``rnnoise``.
Only the copy sent to ElevenLabs / Whisper is cleaned: YAMNet, the tone
analyzer (emotion2vec, shout/laughter, RMS) and the A6 room floor keep the
raw clip. Any failure returns the raw clip (logged), so STT never loses audio.

- ``noisereduce``: non-stationary spectral gating (numpy/scipy, in
  requirements.txt).
- ``rnnoise``: Xiph RNNoise (C, ~1 % of a Pi core at 48 kHz) through the
  shared library shipped in the ``pyrnnoise`` wheel. Install it without its
  heavy extras: ``pip install --no-deps pyrnnoise==0.4.6``. The library is
  loaded directly, so pyrnnoise's own Python wrapper (audiolab, matplotlib)
  is never imported.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import platform
import threading
import time

import numpy as np

METHODS = ("off", "noisereduce", "rnnoise")
ENV = "ECHOSENSE_NOISE_SUPPRESSION"


def method_from_environment(environ=None):
    environ = os.environ if environ is None else environ
    value = str(environ.get(ENV, "off") or "off").strip().lower()
    if value in ("", "0", "false", "none", "no"):
        return "off"
    if value not in METHODS:
        print(f"[NOISE_SUPPRESSION] unknown_method={value} using=off")
        return "off"
    return value


class _NoiseReduce:
    name = "noisereduce"

    def __init__(self, prop_decrease=0.75):
        import noisereduce

        self._reduce = noisereduce.reduce_noise
        self.prop_decrease = float(prop_decrease)

    def __call__(self, audio, sample_rate):
        return self._reduce(y=audio, sr=sample_rate, stationary=False,
                            prop_decrease=self.prop_decrease)


def _rnnoise_library():
    spec = importlib.util.find_spec("pyrnnoise")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("pyrnnoise not installed (pip install --no-deps pyrnnoise==0.4.6)")
    folder = Path(list(spec.submodule_search_locations)[0])
    name = {"Darwin": "librnnoise.dylib", "Windows": "rnnoise.dll"}.get(platform.system(), "librnnoise.so")
    lib = ctypes.CDLL(str(folder / name))
    lib.rnnoise_create.argtypes = [ctypes.c_void_p]
    lib.rnnoise_create.restype = ctypes.c_void_p
    lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
    lib.rnnoise_get_frame_size.restype = ctypes.c_int
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                          ctypes.POINTER(ctypes.c_float)]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    return lib


class _RNNoise:
    """RNNoise runs at 48 kHz: 16 kHz is resampled up and back (x3)."""

    name = "rnnoise"
    RATE = 48000

    def __init__(self):
        from scipy.signal import resample_poly

        self._resample = resample_poly
        self._lib = _rnnoise_library()
        self._frame = int(self._lib.rnnoise_get_frame_size())
        self._lock = threading.Lock()

    def __call__(self, audio, sample_rate):
        up = self._resample(audio.astype(np.float64), self.RATE, sample_rate) * 32768.0
        n = self._frame
        pad = (-len(up)) % n
        x = np.concatenate((up, np.zeros(pad))).astype(np.float32)
        out = np.empty_like(x)
        with self._lock:
            state = self._lib.rnnoise_create(None)
            try:
                fp = ctypes.POINTER(ctypes.c_float)
                for i in range(0, len(x), n):
                    src = np.ascontiguousarray(x[i:i + n])
                    dst = out[i:i + n]
                    self._lib.rnnoise_process_frame(state, dst.ctypes.data_as(fp), src.ctypes.data_as(fp))
            finally:
                self._lib.rnnoise_destroy(state)
        # RNNoise output lags its input by one frame (10 ms): realign.
        out = np.concatenate((out[n:], np.zeros(n, np.float32)))[: len(up)]
        down = self._resample(out.astype(np.float64) / 32768.0, sample_rate, self.RATE)
        return down[: len(audio)]


class NoiseSuppressor:
    """Callable clip -> cleaned clip; ``off`` (or any failure) returns the input."""

    def __init__(self, method="off"):
        self.method = method
        self._impl = None
        self.calls = 0
        self.compute_s = 0.0
        self.audio_s = 0.0
        if method == "off":
            return
        try:
            self._impl = _NoiseReduce() if method == "noisereduce" else _RNNoise()
            print(f"[NOISE_SUPPRESSION] method={method} applies_to=stt_only")
        except Exception as exc:
            print(f"[NOISE_SUPPRESSION] method={method} unavailable={type(exc).__name__}: {exc} using=off")
            self.method = "off"

    @classmethod
    def from_environment(cls, environ=None):
        return cls(method_from_environment(environ))

    @property
    def enabled(self):
        return self._impl is not None

    def __call__(self, audio, sample_rate=16000):
        if self._impl is None:
            return audio
        x = np.asarray(audio, dtype=np.float32)
        if x.size < sample_rate // 10:
            return audio
        started = time.perf_counter()
        try:
            y = np.clip(np.asarray(self._impl(x, sample_rate), dtype=np.float32), -1.0, 1.0)
        except Exception as exc:
            print(f"[NOISE_SUPPRESSION] failed={type(exc).__name__} using=raw")
            return audio
        if y.shape != x.shape or not np.all(np.isfinite(y)):
            print("[NOISE_SUPPRESSION] failed=bad_output using=raw")
            return audio
        self.calls += 1
        self.compute_s += time.perf_counter() - started
        self.audio_s += x.size / sample_rate
        return y

    def cost_per_audio_second_ms(self):
        return 1000.0 * self.compute_s / self.audio_s if self.audio_s else 0.0
