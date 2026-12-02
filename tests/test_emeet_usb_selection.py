import unittest

from audio.shared_source import PyAudioSharedSource, requires_usb, select_input_device

MAC_BOTH = [
    {"index": 0, "name": "MacBook Pro Microphone", "maxInputChannels": 1, "defaultSampleRate": 48000},
    {"index": 3, "name": "EMEET OfficeCore M0 Plus", "maxInputChannels": 1, "defaultSampleRate": 16000},
    {"index": 5, "name": "EMEET OfficeCore M0 Plus", "maxInputChannels": 2, "defaultSampleRate": 48000},
]
PI_BOTH = [
    {"index": 1, "name": "EMEET OfficeCore M0 Plus", "maxInputChannels": 1},
    {"index": 2, "name": "EMEET OfficeCore M0 Plus: USB Audio (hw:2,0)", "maxInputChannels": 2},
    {"index": 7, "name": "default", "maxInputChannels": 32},
]


class EmeetUsbSelectionTests(unittest.TestCase):
    def test_usb_twin_wins_even_when_bluetooth_listed_first(self):
        for pref in ("EMEET", "EMEET OfficeCore M0 Plus", "EMEET M0 Plus"):
            self.assertEqual(select_input_device(MAC_BOTH, preferred_name=pref)["index"], 5, pref)

    def test_pi_alsa_usb_card_wins(self):
        chosen = select_input_device(PI_BOTH, preferred_name="EMEET OfficeCore M0 Plus")
        self.assertEqual(chosen["index"], 2)

    def test_pi_alsa_hw_card_counts_as_usb_with_one_channel(self):
        devices = [{"index": 4, "name": "EMEET M0 Plus: Audio (hw:1,0)", "maxInputChannels": 1}]
        self.assertEqual(select_input_device(devices, preferred_name="EMEET")["index"], 4)

    def test_only_bluetooth_fails_clearly_even_when_not_strict(self):
        only_bt = [MAC_BOTH[0], MAC_BOTH[1]]
        for strict in (True, False):
            with self.assertRaisesRegex(RuntimeError, "Bluetooth.*USB cable"):
                select_input_device(only_bt, preferred_name="EMEET", strict=strict)

    def test_named_bluetooth_device_rejected(self):
        devices = [{"index": 1, "name": "EMEET M0 Plus Hands-Free", "maxInputChannels": 2}]
        with self.assertRaises(RuntimeError):
            select_input_device(devices, preferred_name="EMEET")

    def test_other_mics_unchanged(self):
        self.assertFalse(requires_usb("MacBook Pro"))
        chosen = select_input_device(MAC_BOTH, preferred_name="MacBook Pro")
        self.assertEqual(chosen["index"], 0)

    def test_startup_log_reports_device_channels_rate(self):
        class FakeStream:
            def read(self, n, exception_on_overflow=False):
                raise OSError("stop")

            def stop_stream(self):
                pass

            def close(self):
                pass

        class FakePA:
            opened = {}

            def get_device_count(self):
                return len(devices)

            def get_device_info_by_index(self, i):
                return devices[i]

            def open(self, **kwargs):
                FakePA.opened = kwargs
                return FakeStream()

            def terminate(self):
                pass

        devices = [dict(d, index=i) for i, d in enumerate(MAC_BOTH)]
        import contextlib
        import io

        source = PyAudioSharedSource(preferred_name="EMEET", strict=True, pyaudio_factory=FakePA)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            source.start()
            source.stop()
        log = out.getvalue()
        self.assertEqual(FakePA.opened["input_device_index"], 2)
        self.assertEqual(FakePA.opened["channels"], 2)
        self.assertEqual(FakePA.opened["rate"], 16000)
        self.assertIn("device_name=EMEET OfficeCore M0 Plus", log)
        self.assertIn("input_channels=2", log)
        self.assertIn("device_default_rate=48000", log)
        self.assertIn("sample_rate=16000", log)
        self.assertIn("usb=true", log)


if __name__ == "__main__":
    unittest.main()
