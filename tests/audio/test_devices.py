import numpy as np

from voice.audio import devices as audio
from voice.config import AudioConfig


class FakeSoundDevice:
    def __init__(self):
        self.played = None
        self.rec_args = None
        self.play_args = None
        self.waited = 0

    def rec(self, frames, **kwargs):
        self.rec_args = (frames, kwargs)
        return np.full((frames, kwargs["channels"]), 0.25, dtype="float32")

    def play(self, samples, **kwargs):
        self.played = samples
        self.play_args = kwargs

    def wait(self):
        self.waited += 1


def test_record_requests_correct_frame_count(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setattr(audio, "sd", fake)
    cfg = AudioConfig(sample_rate=16000, channels=1)

    samples = audio.record(cfg, 3.0)

    frames, kwargs = fake.rec_args
    assert frames == 48000
    assert kwargs["samplerate"] == 16000
    assert kwargs["channels"] == 1
    assert kwargs["dtype"] == "float32"
    assert samples.shape == (48000, 1)
    assert fake.waited == 1


def test_record_passes_input_device(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setattr(audio, "sd", fake)

    audio.record(AudioConfig(input_device=2), 1.0)

    assert fake.rec_args[1]["device"] == 2


def test_play_passes_samples_and_output_device(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setattr(audio, "sd", fake)
    samples = np.zeros((100, 1), dtype="float32")

    audio.play(AudioConfig(sample_rate=16000, output_device="speakers"), samples)

    assert fake.played is samples
    assert fake.play_args["samplerate"] == 16000
    assert fake.play_args["device"] == "speakers"
    assert fake.waited == 1


def test_play_uses_explicit_sample_rate_over_config(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setattr(audio, "sd", fake)

    audio.play(AudioConfig(sample_rate=16000), np.zeros(10, dtype="float32"), sample_rate=22050)

    assert fake.play_args["samplerate"] == 22050
