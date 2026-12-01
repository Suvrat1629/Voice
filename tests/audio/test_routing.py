import logging
from types import SimpleNamespace

import pytest
import sounddevice as real_sd

from voice.audio import routing

BUILT_IN = {"name": "HD-Audio Generic: Analog (hw:1,0)", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 48000}
SERVER = {"name": "pipewire", "max_input_channels": 128, "max_output_channels": 128, "default_samplerate": 44100}
HDMI = {"name": "HDMI 0", "max_input_channels": 0, "max_output_channels": 8, "default_samplerate": 44100}


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def fake_sd(devices, refuse=lambda kwargs: False):
    def query(device=None, kind=None):
        if device is None and kind is None:
            return devices
        usable = [d for d in devices if d[f"max_{kind}_channels"] > 0]
        if device is None:
            return usable[0]
        if isinstance(device, int):
            return devices[device]
        for d in usable:
            if device.lower() in d["name"].lower():
                return d
        raise ValueError(f"No {kind} device matching {device!r}")

    def make(**kwargs):
        if refuse(kwargs):
            raise real_sd.PortAudioError("Invalid sample rate")
        return FakeStream(**kwargs)

    return SimpleNamespace(
        query_devices=query, InputStream=make, OutputStream=make, PortAudioError=real_sd.PortAudioError
    )


@pytest.fixture
def sd(monkeypatch):
    def install(devices, refuse=lambda kwargs: False):
        fake = fake_sd(devices, refuse)
        monkeypatch.setattr(routing, "sd", fake)
        return fake

    return install


def test_a_configured_device_that_exists_is_used(sd):
    sd([BUILT_IN, SERVER])
    assert routing.choose_device("pipewire", "input", "linux") == "pipewire"
    assert routing.choose_device(0, "input", "linux") == 0


def test_a_missing_device_falls_back_to_the_automatic_choice_with_a_warning(sd, caplog):
    sd([BUILT_IN, SERVER])
    with caplog.at_level(logging.WARNING):
        assert routing.choose_device("headset", "input", "linux") == "pipewire"
    assert "headset" in caplog.text


def test_on_linux_a_sound_server_device_is_preferred(sd):
    sd([BUILT_IN, SERVER])
    assert routing.choose_device(None, "input", "linux") == "pipewire"
    assert routing.choose_device(None, "output", "linux") == "pipewire"


def test_on_linux_without_a_sound_server_the_system_default_is_used(sd):
    sd([BUILT_IN])
    assert routing.choose_device(None, "input", "linux") is None


def test_a_device_without_the_right_channels_is_not_chosen(sd):
    sd([HDMI, {**SERVER, "max_output_channels": 0}])
    assert routing.choose_device(None, "output", "linux") is None


def test_other_systems_use_the_system_default(sd):
    sd([BUILT_IN, SERVER])
    assert routing.choose_device(None, "input", "darwin") is None
    assert routing.choose_device(None, "input", "win32") is None
