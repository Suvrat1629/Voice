import threading
import time

import numpy as np
import pytest

from voice.audio import devices
from voice.audio.devices import Speaker
from voice.config import AudioConfig


class FakeOutputStream:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.finished_callback = kwargs["finished_callback"]
        self.started = False
        self.closed = False
        self.stopped = False
        FakeOutputStream.instances.append(self)

    def start(self):
        self.started = True
        threading.Thread(target=self._drive, daemon=True).start()

    def _drive(self):
        frames = 100
        while not self.closed:
            outdata = np.full((frames, 1), 7.0, dtype="float32")
            try:
                self.callback(outdata, frames, None, None)
            except devices.sd.CallbackStop:
                self.finished_callback()
                return
            self.last = outdata
            time.sleep(0.001)

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_stream(monkeypatch):
    FakeOutputStream.instances = []
    monkeypatch.setattr(devices.sd, "OutputStream", FakeOutputStream)


def test_play_plays_everything_and_closes_the_stream():
    speaker = Speaker(AudioConfig(output_device="pipewire"))
    speaker.play(np.ones(350, dtype="float32"), 24000)
    stream = FakeOutputStream.instances[0]
    assert stream.started and stream.closed
    assert stream.kwargs["samplerate"] == 24000
    assert stream.kwargs["device"] == "pipewire"
    assert stream.kwargs["channels"] == 1


def test_play_never_calls_stop_on_the_stream():
    Speaker(AudioConfig()).play(np.ones(250, dtype="float32"), 24000)
    assert not FakeOutputStream.instances[0].stopped


def test_play_uses_the_config_rate_by_default():
    Speaker(AudioConfig(sample_rate=16000)).play(np.ones(120, dtype="float32"))
    assert FakeOutputStream.instances[0].kwargs["samplerate"] == 16000


def test_the_callback_pads_the_last_block_with_silence():
    speaker = Speaker(AudioConfig())
    outputs = []
    original = FakeOutputStream.__init__

    def capture(self, **kwargs):
        original(self, **kwargs)
        real = self.callback

        def wrapped(outdata, frames, ti, st):
            try:
                real(outdata, frames, ti, st)
            finally:
                outputs.append(outdata.copy())

        self.callback = wrapped

    FakeOutputStream.__init__ = capture
    try:
        speaker.play(np.ones(150, dtype="float32"), 24000)
    finally:
        FakeOutputStream.__init__ = original
    assert outputs[0][:, 0].tolist() == [1.0] * 100
    assert outputs[1][:50, 0].tolist() == [1.0] * 50
    assert outputs[1][50:, 0].tolist() == [0.0] * 50


def test_stop_ends_playback_early():
    speaker = Speaker(AudioConfig())
    long_audio = np.ones(10_000_000, dtype="float32")
    worker = threading.Thread(target=speaker.play, args=(long_audio, 24000))
    worker.start()
    time.sleep(0.05)
    speaker.stop()
    worker.join(2)
    assert not worker.is_alive()
    assert FakeOutputStream.instances[0].closed


def test_stop_with_nothing_playing_does_nothing():
    Speaker(AudioConfig()).stop()


def test_a_stop_does_not_affect_the_next_playback():
    speaker = Speaker(AudioConfig())
    speaker.stop()
    speaker.play(np.ones(250, dtype="float32"), 24000)
    assert FakeOutputStream.instances[0].closed


def test_the_stream_is_closed_even_if_it_fails_to_start(monkeypatch):
    class Broken(FakeOutputStream):
        def start(self):
            raise RuntimeError("no device")

    monkeypatch.setattr(devices.sd, "OutputStream", Broken)
    with pytest.raises(RuntimeError, match="no device"):
        Speaker(AudioConfig()).play(np.ones(10, dtype="float32"), 24000)
    assert FakeOutputStream.instances[0].closed


def test_ducking_lowers_the_volume_and_restoring_brings_it_back():
    speaker = Speaker(AudioConfig())
    outputs = []
    original = FakeOutputStream.__init__

    def capture(self, **kwargs):
        original(self, **kwargs)
        real = self.callback

        def wrapped(outdata, frames, ti, st):
            try:
                real(outdata, frames, ti, st)
            finally:
                outputs.append(outdata.copy())

        self.callback = wrapped

    FakeOutputStream.__init__ = capture
    try:
        speaker.duck(True)
        speaker.play(np.ones(100, dtype="float32"), 24000)
        speaker.duck(False)
        speaker.play(np.ones(100, dtype="float32"), 24000)
    finally:
        FakeOutputStream.__init__ = original
    assert outputs[0][0, 0] == pytest.approx(devices.DUCKED_GAIN)
    assert outputs[-1][0, 0] == pytest.approx(1.0)


def test_stop_restores_the_volume_so_the_next_reply_is_audible():
    speaker = Speaker(AudioConfig())
    speaker.duck(True)
    speaker.stop()
    assert speaker._gain == 1.0
