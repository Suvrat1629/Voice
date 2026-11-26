import numpy as np

from voice import listener
from voice.config import AudioConfig, VadConfig
from voice.segmenter import SpeechStart, UtteranceEnd, UtteranceSegmenter


class ValueAsProbabilityVad:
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


def test_detect_events_finds_one_utterance():
    chunks = [np.full(512, p, dtype="float32") for p in [0.0] * 5 + [0.9] * 10 + [0.0] * 25]
    segmenter = UtteranceSegmenter(VadConfig(), 512, 16000)

    events = list(listener.detect_events(chunks, ValueAsProbabilityVad(), segmenter))

    assert [type(e) for e in events] == [SpeechStart, UtteranceEnd]


def test_detect_events_is_lazy():
    seen = []

    def chunks():
        for p in [0.9] * 3:
            seen.append(p)
            yield np.full(512, p, dtype="float32")

    segmenter = UtteranceSegmenter(VadConfig(), 512, 16000)
    events = listener.detect_events(chunks(), ValueAsProbabilityVad(), segmenter)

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


class FakeVad:
    chunk_samples = 512

    def reset(self):
        self.was_reset = True

    def probability(self, chunk):
        return float(chunk[0])


def fake_mic_with(chunks):
    from contextlib import contextmanager

    @contextmanager
    def fake_mic(cfg, chunk_samples):
        yield iter(chunks)

    return fake_mic


def test_listen_for_utterance_returns_the_first_utterance(monkeypatch):
    probabilities = [0.0] * 5 + [0.9] * 10 + [0.0] * 25 + [0.9] * 10 + [0.0] * 25
    chunks = [np.full(512, p, dtype="float32") for p in probabilities]
    monkeypatch.setattr(listener, "mic_chunks", fake_mic_with(chunks))
    vad = FakeVad()

    audio = listener.listen_for_utterance(AudioConfig(), vad, VadConfig())

    assert vad.was_reset
    assert 10 * 512 < len(audio) < 50 * 512


def test_listen_for_utterance_returns_none_when_mic_ends(monkeypatch):
    chunks = [np.zeros(512, dtype="float32") for _ in range(20)]
    monkeypatch.setattr(listener, "mic_chunks", fake_mic_with(chunks))
    assert listener.listen_for_utterance(AudioConfig(), FakeVad(), VadConfig()) is None
