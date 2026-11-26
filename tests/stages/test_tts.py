import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voice.config import TtsConfig
from voice.stages.tts import (
    KokoroTTS,
    PiperTTS,
    SpeechChunk,
    TtsConfigError,
    _default_kokoro_loader,
    _default_piper_loader,
    create_tts,
)


def piper_chunk(values, rate=22050):
    return SimpleNamespace(audio_float_array=np.array(values, dtype="float32"), sample_rate=rate)


class FakeVoice:
    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return iter(self.chunks)


def make_tts(chunks):
    voice = FakeVoice(chunks)
    loads = []

    def loader(cfg):
        loads.append(cfg)
        return voice

    return PiperTTS(TtsConfig(), voice_loader=loader), voice, loads


def test_stream_yields_speech_chunks():
    tts, _, _ = make_tts([piper_chunk([0.1, 0.2]), piper_chunk([0.3])])
    chunks = list(tts.stream("hello"))
    assert [c.sample_rate for c in chunks] == [22050, 22050]
    assert np.allclose(chunks[0].samples, [0.1, 0.2])
    assert isinstance(chunks[0], SpeechChunk)


def test_text_is_passed_to_the_voice():
    tts, voice, _ = make_tts([piper_chunk([0.1])])
    list(tts.stream("hello there"))
    assert voice.texts == ["hello there"]


def test_blank_text_produces_nothing_and_does_not_load():
    tts, voice, loads = make_tts([piper_chunk([0.1])])
    assert list(tts.stream("   ")) == []
    assert loads == []
    assert voice.texts == []


def test_voice_is_loaded_once_and_lazily():
    tts, _, loads = make_tts([piper_chunk([0.1])])
    assert loads == []
    list(tts.stream("a"))
    list(tts.stream("b"))
    assert len(loads) == 1


def test_synthesize_joins_chunks():
    tts, _, _ = make_tts([piper_chunk([0.1, 0.2]), piper_chunk([0.3])])
    speech = tts.synthesize("hello")
    assert np.allclose(speech.samples, [0.1, 0.2, 0.3])
    assert speech.sample_rate == 22050


def test_synthesize_blank_text_returns_none():
    tts, _, _ = make_tts([])
    assert tts.synthesize("") is None


def test_synthesize_with_no_audio_returns_none():
    tts, _, _ = make_tts([])
    assert tts.synthesize("hello") is None


def test_mixed_sample_rates_are_rejected():
    tts, _, _ = make_tts([piper_chunk([0.1], 22050), piper_chunk([0.2], 16000)])
    with pytest.raises(ValueError, match="mixed sample rates"):
        tts.synthesize("hello")


def test_synthesis_is_logged(caplog):
    caplog.set_level(logging.INFO)
    tts, _, _ = make_tts([piper_chunk([0.1] * 22050)])
    tts.synthesize("hello")
    assert "TTS 1.00 s of audio" in caplog.text


def test_missing_piper_voice_explains_how_to_download(tmp_path):
    cfg = TtsConfig(piper_voice_path=str(tmp_path / "missing.onnx"))
    with pytest.raises(TtsConfigError, match="download_voices"):
        _default_piper_loader(cfg)


class FakeKokoro:
    def __init__(self, samples, rate=24000):
        self.samples = samples
        self.rate = rate
        self.calls = []

    def create(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return np.array(self.samples, dtype="float32"), self.rate


def make_kokoro(samples=(0.1, 0.2, 0.3), cfg=None):
    model = FakeKokoro(samples)
    loads = []

    def loader(c):
        loads.append(c)
        return model

    return KokoroTTS(cfg or TtsConfig(), model_loader=loader), model, loads


def test_kokoro_returns_audio_at_its_own_sample_rate():
    tts, _, _ = make_kokoro()
    speech = tts.synthesize("hello")
    assert speech.sample_rate == 24000
    assert np.allclose(speech.samples, [0.1, 0.2, 0.3])


def test_kokoro_passes_voice_speed_and_language():
    cfg = TtsConfig(kokoro_voice="af_bella", kokoro_speed=1.2, kokoro_lang="en-gb")
    tts, model, _ = make_kokoro(cfg=cfg)
    tts.synthesize("hello there")
    text, kwargs = model.calls[0]
    assert text == "hello there"
    assert kwargs == {"voice": "af_bella", "speed": 1.2, "lang": "en-gb"}


def test_kokoro_blank_text_does_not_load_or_synthesize():
    tts, model, loads = make_kokoro()
    assert tts.synthesize("  ") is None
    assert loads == []
    assert model.calls == []


def test_kokoro_loads_once_and_lazily():
    tts, _, loads = make_kokoro()
    assert loads == []
    tts.synthesize("a")
    tts.synthesize("b")
    assert len(loads) == 1


def test_kokoro_empty_audio_returns_none():
    tts, _, _ = make_kokoro(samples=())
    assert tts.synthesize("hello") is None


def test_kokoro_synthesis_is_logged(caplog):
    caplog.set_level(logging.INFO)
    tts, _, _ = make_kokoro(samples=[0.1] * 24000)
    tts.synthesize("hello")
    assert "TTS 1.00 s of audio" in caplog.text


def test_missing_kokoro_files_explain_how_to_get_them(tmp_path):
    cfg = TtsConfig(kokoro_model_path=str(tmp_path / "missing.onnx"))
    with pytest.raises(TtsConfigError, match="model-files"):
        _default_kokoro_loader(cfg)


def test_missing_kokoro_voices_file_is_reported(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    cfg = TtsConfig(kokoro_model_path=str(model), kokoro_voices_path=str(tmp_path / "voices.bin"))
    with pytest.raises(TtsConfigError, match="voices.bin"):
        _default_kokoro_loader(cfg)


def test_factory_builds_the_configured_provider():
    assert isinstance(create_tts(TtsConfig(provider="kokoro")), KokoroTTS)
    assert isinstance(create_tts(TtsConfig(provider="piper")), PiperTTS)


def test_factory_rejects_unknown_provider():
    with pytest.raises(TtsConfigError, match="Unknown TTS provider 'bogus'"):
        create_tts(TtsConfig(provider="bogus"))


def test_default_provider_is_kokoro():
    assert TtsConfig().provider == "kokoro"


@pytest.mark.slow
@pytest.mark.skipif(
    not Path("models/piper/en_US-lessac-medium.onnx").exists(), reason="voice not downloaded"
)
def test_real_piper_voice_produces_audio():
    speech = PiperTTS(TtsConfig()).synthesize("Hello, how are you?")
    assert speech.sample_rate == 22050
    assert len(speech.samples) > 22050 // 2
    assert np.abs(speech.samples).max() > 0.01


@pytest.mark.slow
@pytest.mark.skipif(
    not Path("models/kokoro/kokoro-v1.0.onnx").exists(), reason="Kokoro not downloaded"
)
def test_real_kokoro_voice_produces_audio():
    speech = KokoroTTS(TtsConfig()).synthesize("Hello, how are you?")
    assert speech.sample_rate == 24000
    assert len(speech.samples) > 24000 // 2
    assert np.abs(speech.samples).max() > 0.01
