"""Tests for output/input device selection (voice_mode.audio_devices).

The module wraps sounddevice/PortAudio; these tests stub the ``sd`` object it
imported so we can exercise the selection policy and the re-init guard without
real hardware.
"""
import importlib

import pytest


@pytest.fixture
def ad(monkeypatch):
    """Reload audio_devices with a stub sounddevice and a reset stream count."""
    import voice_mode.audio_devices as ad

    importlib.reload(ad)

    class FakeSD:
        def __init__(self):
            self.devices = []
            self.default_input_name = ""
            self.terminate_calls = 0
            self.initialize_calls = 0
            # If set, a re-init swaps this in — simulates a hot-plugged device
            # becoming visible only after PortAudio is re-initialized.
            self.devices_after_refresh = None

        def query_devices(self, kind=None):
            if kind == "input":
                for d in self.devices:
                    if d["name"] == self.default_input_name:
                        return d
                return {"name": self.default_input_name}
            return self.devices

        def _terminate(self):
            self.terminate_calls += 1

        def _initialize(self):
            self.initialize_calls += 1
            if self.devices_after_refresh is not None:
                self.devices = self.devices_after_refresh

    fake = FakeSD()
    monkeypatch.setattr(ad, "sd", fake)
    ad._open_streams = 0
    return ad, fake


def _dev(name, out=0, inp=0):
    return {"name": name, "max_output_channels": out, "max_input_channels": inp}


def _macos_freeclip_layout(fake):
    # macOS exposes a BT headset as two PortAudio devices: an HFP mic (in-only)
    # and an A2DP output (out-only). FreeClip is the default for both.
    fake.devices = [
        _dev("MacBook Pro Microphone", out=0, inp=1),
        _dev("MacBook Pro Speakers", out=2, inp=0),
        _dev("HUAWEI FreeClip 2", out=0, inp=1),
        _dev("HUAWEI FreeClip 2", out=2, inp=0),
    ]
    fake.default_input_name = "HUAWEI FreeClip 2"


def test_output_prefers_connected_device(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    idx, name = mod.resolve_output_device()
    # Must pick the output-capable endpoint (index 3), not the in-only one.
    assert idx == 3
    assert name == "HUAWEI FreeClip 2"
    # Already connected -> no PortAudio churn (would clip Bluetooth playback).
    assert fake.terminate_calls == 0


def test_output_reinits_to_discover_hotplugged_device(ad, monkeypatch):
    mod, fake = ad
    # Preferred device absent from the initial enumeration...
    fake.devices = [
        _dev("MacBook Pro Microphone", out=0, inp=1),
        _dev("MacBook Pro Speakers", out=2, inp=0),
    ]
    # ...but appears after a re-init (as if just paired).
    fake.devices_after_refresh = [
        _dev("MacBook Pro Microphone", out=0, inp=1),
        _dev("MacBook Pro Speakers", out=2, inp=0),
        _dev("HUAWEI FreeClip 2", out=2, inp=0),
    ]
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    idx, name = mod.resolve_output_device()
    assert name == "HUAWEI FreeClip 2"
    assert fake.terminate_calls == 1  # one re-init to discover it


def test_output_falls_back_to_default_when_absent(ad, monkeypatch):
    mod, fake = ad
    fake.devices = [
        _dev("MacBook Pro Microphone", out=0, inp=1),
        _dev("MacBook Pro Speakers", out=2, inp=0),
    ]
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip,AirPods")
    assert mod.resolve_output_device() == (None, None)


def test_output_no_pref_uses_default(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.delenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", raising=False)
    assert mod.resolve_output_device() == (None, None)


def test_input_excludes_bluetooth_and_falls_back_to_builtin(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_STT_EXCLUDED_INPUT_DEVICES", "HUAWEI FreeClip")
    idx, name = mod.resolve_input_device()
    assert idx == 0
    assert name == "MacBook Pro Microphone"
    # Built-in mic was already enumerated -> no re-init churn.
    assert fake.terminate_calls == 0


def test_input_default_acceptable_returns_none(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    fake.default_input_name = "MacBook Pro Microphone"  # already a good mic
    monkeypatch.setenv("VOICEMODE_STT_EXCLUDED_INPUT_DEVICES", "HUAWEI FreeClip")
    assert mod.resolve_input_device() == (None, None)


def test_input_no_exclusions_uses_default(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.delenv("VOICEMODE_STT_EXCLUDED_INPUT_DEVICES", raising=False)
    assert mod.resolve_input_device() == (None, None)


def test_refresh_skipped_while_stream_open(ad, monkeypatch):
    mod, fake = ad
    # Preferred device absent -> resolution WOULD try to re-init to discover it,
    # but a stream is open, so the re-init must be skipped (terminating PortAudio
    # would invalidate the live stream).
    fake.devices = [
        _dev("MacBook Pro Microphone", out=0, inp=1),
        _dev("MacBook Pro Speakers", out=2, inp=0),
    ]
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    mod.stream_open()
    try:
        assert mod.resolve_output_device() == (None, None)
        assert fake.terminate_calls == 0  # never terminate under a live stream
    finally:
        mod.stream_closed()


def test_stream_count_never_negative(ad):
    mod, _ = ad
    mod.stream_closed()
    mod.stream_closed()
    assert mod._open_streams == 0


class _FakeStream:
    """Minimal sd.OutputStream stand-in."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False

    def start(self):
        self.started = True


def _stub_output_stream(fake, failures):
    """Make ``fake.OutputStream`` raise for the first ``failures`` opens.

    Mirrors the real failure: a stale device index is still *found* in the
    cached enumeration, so resolution succeeds and only the open blows up.
    """
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        if len(calls) <= failures:
            raise RuntimeError(
                "Error opening OutputStream: Internal PortAudio error "
                "[PaErrorCode -9986]")
        return _FakeStream(**kwargs)

    fake.OutputStream = factory
    return calls


def test_open_output_stream_no_retry_when_open_succeeds(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    calls = _stub_output_stream(fake, failures=0)

    stream, name = mod.open_output_stream(samplerate=24000, channels=1, dtype="int16")

    assert stream.started
    assert name == "HUAWEI FreeClip 2"
    assert len(calls) == 1
    # The happy path must not re-init: doing so clips the start of A2DP playback.
    assert fake.terminate_calls == 0
    assert mod._open_streams == 1


def test_open_output_stream_refreshes_and_retries_on_stale_device(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    calls = _stub_output_stream(fake, failures=1)

    stream, name = mod.open_output_stream(samplerate=24000, channels=1, dtype="int16")

    assert stream.started
    assert name == "HUAWEI FreeClip 2"
    assert len(calls) == 2
    assert fake.terminate_calls == 1 and fake.initialize_calls == 1
    # Exactly one count is held, not two: the failed open gave its own back.
    assert mod._open_streams == 1


def test_open_output_stream_gives_back_its_count_when_both_opens_fail(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    calls = _stub_output_stream(fake, failures=2)

    with pytest.raises(RuntimeError):
        mod.open_output_stream(samplerate=24000, channels=1, dtype="int16")

    assert len(calls) == 2
    # A leaked count would wedge every later refresh: _refresh_if_idle is a
    # no-op while any stream is thought to be open.
    assert mod._open_streams == 0


def test_open_output_stream_does_not_refresh_while_another_stream_is_open(ad, monkeypatch):
    mod, fake = ad
    _macos_freeclip_layout(fake)
    monkeypatch.setenv("VOICEMODE_TTS_PREFERRED_OUTPUT_DEVICES", "HUAWEI FreeClip")
    _stub_output_stream(fake, failures=1)
    mod.stream_open()  # a concurrent playback holds a live stream

    stream, _ = mod.open_output_stream(samplerate=24000, channels=1, dtype="int16")

    assert stream.started
    # Retried, but terminating PortAudio would have invalidated the live stream.
    assert fake.terminate_calls == 0
