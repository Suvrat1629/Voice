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
            outdata = np.full((frames, self.kwargs.get("channels", 1)), 7.0, dtype="float32")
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
    deadline = time.monotonic() + 2
    while not (FakeOutputStream.instances and FakeOutputStream.instances[0].started):
        assert time.monotonic() < deadline
        time.sleep(0.005)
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


def test_the_volume_setting_scales_everything_the_speaker_plays():
    speaker = Speaker(AudioConfig(), volume=0.5)
    seen = []
    original = FakeOutputStream.__init__

    def capture(self, **kwargs):
        original(self, **kwargs)
        real = self.callback

        def wrapped(outdata, frames, ti, st):
            try:
                real(outdata, frames, ti, st)
            finally:
                seen.append(float(outdata[0, 0]))

        self.callback = wrapped

    FakeOutputStream.__init__ = capture
    try:
        speaker.play(np.ones(100, dtype="float32"), 24000)
    finally:
        FakeOutputStream.__init__ = original
    assert seen[0] == pytest.approx(0.5)


def test_holding_pauses_the_audio_and_releasing_resumes_where_it_stopped():
    speaker = Speaker(AudioConfig())
    ramp = np.arange(1, 501, dtype="float32")
    heard = []
    original = FakeOutputStream.__init__

    def capture(self, **kwargs):
        original(self, **kwargs)
        real = self.callback

        def wrapped(outdata, frames, ti, st):
            try:
                real(outdata, frames, ti, st)
            finally:
                heard.append(outdata[:, 0].copy())

        self.callback = wrapped

    FakeOutputStream.__init__ = capture
    try:
        worker = threading.Thread(target=speaker.play, args=(ramp, 24000))
        speaker.hold(True)
        worker.start()
        time.sleep(0.1)
        silent_blocks = len(heard)
        assert silent_blocks > 0
        assert all(not block.any() for block in heard)
        speaker.hold(False)
        worker.join(3)
    finally:
        FakeOutputStream.__init__ = original

    assert not worker.is_alive()
    played = np.concatenate([block for block in heard if block.any()])
    assert played[:500].tolist() == ramp.tolist()


def test_a_long_hold_does_not_cut_the_playback_short():
    speaker = Speaker(AudioConfig())
    speaker.hold(True)
    worker = threading.Thread(target=speaker.play, args=(np.ones(250, dtype="float32"), 24000))
    worker.start()
    time.sleep(0.3)
    assert worker.is_alive()
    speaker.hold(False)
    worker.join(3)
    assert not worker.is_alive()
    assert FakeOutputStream.instances[0].closed


def test_stop_releases_a_hold_and_ends_the_playback():
    speaker = Speaker(AudioConfig())
    speaker.hold(True)
    worker = threading.Thread(target=speaker.play, args=(np.ones(10_000_000, dtype="float32"), 24000))
    worker.start()
    time.sleep(0.1)
    speaker.stop()
    worker.join(3)
    assert not worker.is_alive()
    assert not speaker._held.is_set()


def test_the_next_reply_is_audible_after_an_interruption_while_held():
    speaker = Speaker(AudioConfig())
    speaker.hold(True)
    speaker.stop()
    speaker.play(np.ones(250, dtype="float32"), 24000)
    assert FakeOutputStream.instances[-1].closed


def test_the_speaker_hands_each_block_it_plays_to_the_reference():
    blocks = []
    speaker = Speaker(AudioConfig(), reference=lambda block, rate: blocks.append((block, rate)))
    speaker.play(np.full(350, 0.5, dtype="float32"), 24000)
    assert blocks and all(rate == 24000 for _, rate in blocks)
    assert blocks[0][0].ndim == 1 and blocks[0][0][0] == 0.5
    assert sum(len(b) for b, _ in blocks) >= 350


def test_a_held_speaker_reports_silence_as_the_reference():
    blocks = []
    speaker = Speaker(AudioConfig(), reference=lambda block, rate: blocks.append(block))
    speaker.hold(True)
    worker = threading.Thread(target=speaker.play, args=(np.ones(10_000_000, dtype="float32"), 24000))
    worker.start()
    deadline = time.monotonic() + 2
    while len(blocks) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    speaker.stop()
    worker.join(2)
    assert len(blocks) >= 3 and not any(b.any() for b in blocks)
