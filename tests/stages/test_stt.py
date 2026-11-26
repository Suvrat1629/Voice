import logging
from types import SimpleNamespace

import numpy as np
import pytest

from voice.config import SttConfig
from voice.stages.stt import FasterWhisperSTT


class FakeModel:
    def __init__(self, texts):
        self.texts = texts
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        segments = (SimpleNamespace(text=t) for t in self.texts)
        return segments, SimpleNamespace()


def make_stt(texts, cfg=None):
    model = FakeModel(texts)
    loads = []

    def factory(c):
        loads.append(c)
        return model

    return FasterWhisperSTT(cfg or SttConfig(), model_factory=factory), model, loads


def audio(seconds=1.0):
    return np.zeros(int(16000 * seconds), dtype="float32")


def test_segments_are_joined_and_stripped():
    stt, _, _ = make_stt([" We buy many", " vegetable. "])
    assert stt.transcribe(audio(), 16000).text == "We buy many vegetable."


def test_empty_result_gives_empty_text():
    stt, _, _ = make_stt([])
    assert stt.transcribe(audio(), 16000).text == ""


def test_audio_duration_is_reported():
    stt, _, _ = make_stt(["hi"])
    assert stt.transcribe(audio(2.5), 16000).audio_s == pytest.approx(2.5)


def test_elapsed_time_is_reported():
    stt, _, _ = make_stt(["hi"])
    assert stt.transcribe(audio(), 16000).elapsed_s >= 0.0


def test_wrong_sample_rate_raises():
    stt, _, _ = make_stt(["hi"])
    with pytest.raises(ValueError, match="16000 Hz"):
        stt.transcribe(audio(), 44100)


def test_model_is_loaded_once_and_lazily():
    stt, _, loads = make_stt(["hi"])
    assert loads == []
    stt.transcribe(audio(), 16000)
    stt.transcribe(audio(), 16000)
    assert len(loads) == 1


def test_config_options_reach_the_model():
    cfg = SttConfig(language="en", beam_size=1, initial_prompt="Learner speech.")
    stt, model, _ = make_stt(["hi"], cfg)
    stt.transcribe(audio(), 16000)
    kwargs = model.calls[0][1]
    assert kwargs["language"] == "en"
    assert kwargs["beam_size"] == 1
    assert kwargs["initial_prompt"] == "Learner speech."
    assert kwargs["condition_on_previous_text"] is False


def test_column_shaped_audio_is_flattened():
    stt, model, _ = make_stt(["hi"])
    stt.transcribe(np.zeros((1600, 1), dtype="float32"), 16000)
    assert model.calls[0][0].shape == (1600,)


def test_non_float32_audio_is_converted():
    stt, model, _ = make_stt(["hi"])
    stt.transcribe(np.zeros(1600, dtype="float64"), 16000)
    assert model.calls[0][0].dtype == np.float32


def test_transcript_is_logged(caplog):
    caplog.set_level(logging.INFO)
    stt, _, _ = make_stt(["hello there"])
    stt.transcribe(audio(), 16000)
    assert "hello there" in caplog.text


@pytest.mark.slow
def test_real_model_loads_and_returns_text():
    stt = FasterWhisperSTT(SttConfig())
    transcript = stt.transcribe(audio(2.0), 16000)
    assert isinstance(transcript.text, str)
    assert transcript.audio_s == 2.0


def test_factory_builds_faster_whisper():
    from voice.stages.stt import create_stt

    assert isinstance(create_stt(SttConfig()), FasterWhisperSTT)


def test_factory_rejects_unknown_provider():
    from voice.errors import ConfigError
    from voice.stages.stt import create_stt

    with pytest.raises(ConfigError, match="Unknown STT provider 'deepgram'"):
        create_stt(SttConfig(provider="deepgram"))
