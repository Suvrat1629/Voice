from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from voice.audio import listener
from voice.config import AudioConfig, TurnConfig, VadConfig
from voice.errors import InputExhausted
from voice.audio.segmenter import SpeechStart, UtteranceEnd, UtteranceSegmenter
from voice.stages.turn import SilenceRule


class ValueAsProbabilityVad:
    chunk_samples = 512

    def __init__(self):
        self.was_reset = False

    def reset(self):
        self.was_reset = True

    def probability(self, chunk):
        return float(chunk[0])


class FakeInputStream:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        FakeInputStream.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_segmenter():
    return UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(TurnConfig()))


def chunks_for(probabilities):
    return [np.full(512, p, dtype="float32") for p in probabilities]


ONE_UTTERANCE = [0.0] * 5 + [0.9] * 10 + [0.0] * 25


def fake_mic_with(chunks):
    @contextmanager
    def fake_mic(cfg, chunk_samples):
        yield iter(chunks)

    return fake_mic


def test_detect_events_finds_one_utterance():
    events = list(
        listener.detect_events(chunks_for(ONE_UTTERANCE), ValueAsProbabilityVad(), make_segmenter())
    )
    assert [type(e) for e in events] == [SpeechStart, UtteranceEnd]


def test_detect_events_is_lazy():
    seen = []

    def chunks():
        for p in [0.9] * 3:
            seen.append(p)
            yield np.full(512, p, dtype="float32")

    events = listener.detect_events(chunks(), ValueAsProbabilityVad(), make_segmenter())

    assert seen == []
    next(events)
    assert len(seen) == 3


def test_mic_chunks_opens_stream_with_config(monkeypatch):
    FakeInputStream.instances.clear()
    monkeypatch.setattr(listener.sd, "InputStream", FakeInputStream)
    cfg = AudioConfig(sample_rate=16000, channels=1, input_device="pipewire")

    with listener.mic_chunks(cfg, 512):
        pass

    kwargs = FakeInputStream.instances[0].kwargs
    assert kwargs["samplerate"] == 16000
    assert kwargs["blocksize"] == 512
    assert kwargs["device"] == "pipewire"
    assert kwargs["dtype"] == "float32"


def test_mic_chunks_yields_audio_pushed_by_callback(monkeypatch):
    FakeInputStream.instances.clear()
    monkeypatch.setattr(listener.sd, "InputStream", FakeInputStream)

    with listener.mic_chunks(AudioConfig(), 512) as chunks:
        indata = np.arange(512, dtype="float32").reshape(512, 1)
        FakeInputStream.instances[0].callback(indata, 512, None, None)
        indata[:] = 0
        chunk = next(chunks)

    assert chunk.shape == (512,)
    assert chunk[10] == 10.0


def test_mic_chunks_drops_when_queue_is_full(monkeypatch, caplog):
    FakeInputStream.instances.clear()
    monkeypatch.setattr(listener.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(listener, "MAX_QUEUED_CHUNKS", 2)

    with listener.mic_chunks(AudioConfig(), 512):
        callback = FakeInputStream.instances[0].callback
        for _ in range(3):
            callback(np.zeros((512, 1), dtype="float32"), 512, None, None)

    assert "queue full" in caplog.text


def test_listen_for_utterance_returns_the_first_utterance(monkeypatch):
    chunks = chunks_for(ONE_UTTERANCE + [0.9] * 10 + [0.0] * 25)
    monkeypatch.setattr(listener, "mic_chunks", fake_mic_with(chunks))
    vad = ValueAsProbabilityVad()

    utterance = listener.listen_for_utterance(AudioConfig(), vad, make_segmenter)

    assert vad.was_reset
    assert isinstance(utterance, UtteranceEnd)
    assert 10 * 512 < len(utterance.audio) < 50 * 512


def test_listen_for_utterance_builds_a_fresh_segmenter_each_time(monkeypatch):
    monkeypatch.setattr(listener, "mic_chunks", fake_mic_with(chunks_for(ONE_UTTERANCE)))
    built = []

    def factory():
        built.append(1)
        return make_segmenter()

    listener.listen_for_utterance(AudioConfig(), ValueAsProbabilityVad(), factory)
    assert built == [1]


def test_listen_for_utterance_raises_when_the_mic_ends(monkeypatch):
    monkeypatch.setattr(listener, "mic_chunks", fake_mic_with(chunks_for([0.0] * 20)))
    with pytest.raises(InputExhausted):
        listener.listen_for_utterance(AudioConfig(), ValueAsProbabilityVad(), make_segmenter)


def test_wav_chunks_are_whole_chunks_with_trailing_silence():
    samples = np.ones(1000, dtype="float32")
    chunks = list(listener.wav_chunks(samples, 512, 16000, trailing_silence_s=0.5))
    assert all(len(c) == 512 for c in chunks)
    total = np.concatenate(chunks)
    assert len(total) >= 1000 + 8000
    assert np.all(total[:1000] == 1.0)
    assert np.all(total[1000:] == 0.0)


def test_wav_chunks_pads_a_short_clip_to_one_chunk():
    chunks = list(listener.wav_chunks(np.ones(10, dtype="float32"), 512, 16000, trailing_silence_s=0))
    assert len(chunks) == 1
    assert len(chunks[0]) == 512


def test_wav_chunks_accepts_column_shaped_audio():
    chunks = list(listener.wav_chunks(np.ones((600, 1), dtype="float32"), 512, 16000, 0))
    assert np.concatenate(chunks)[:600].min() == 1.0


def test_utterances_from_chunks_yields_each_utterance_then_exhausts():
    chunks = chunks_for(ONE_UTTERANCE + ONE_UTTERANCE)
    listen = listener.utterances_from_chunks(chunks, ValueAsProbabilityVad(), make_segmenter())

    first = listen()
    second = listen()

    assert isinstance(first, UtteranceEnd) and isinstance(second, UtteranceEnd)
    assert first.audio is not second.audio
    with pytest.raises(InputExhausted):
        listen()


def test_utterances_from_chunks_with_no_speech_is_exhausted_immediately():
    listen = listener.utterances_from_chunks(
        chunks_for([0.0] * 30), ValueAsProbabilityVad(), make_segmenter()
    )
    with pytest.raises(InputExhausted):
        listen()
