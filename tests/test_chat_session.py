import threading
from types import SimpleNamespace

import numpy as np
import pytest

from voice import chat_session
from voice.audio.wavio import read_wav
from voice.chat_session import ChatSession, StoppableSource
from voice.config import load_config
from voice.errors import InputExhausted


class FakeSource:
    def __init__(self, chunk=None):
        self.chunk = chunk
        self.calls = []

    def get(self, timeout=None):
        self.calls.append(timeout)
        return self.chunk


def test_stoppable_source_passes_chunks_through():
    chunk = np.zeros(3, dtype="float32")
    source = StoppableSource(FakeSource(chunk), threading.Event())
    assert source.get(None) is chunk


def test_stoppable_source_ends_the_stream_once_stopped():
    stopped = threading.Event()
    source = StoppableSource(FakeSource(None), stopped)
    stopped.set()
    with pytest.raises(InputExhausted):
        source.get(None)


def test_stoppable_source_keeps_waiting_while_no_audio_and_not_stopped():
    stopped = threading.Event()
    inner = FakeSource(None)
    source = StoppableSource(inner, stopped)
    threading.Timer(0.05, stopped.set).start()
    with pytest.raises(InputExhausted):
        source.get(None)
    assert len(inner.calls) > 1


def test_stoppable_source_returns_none_on_a_short_timeout():
    source = StoppableSource(FakeSource(None), threading.Event())
    assert source.get(0.01) is None


@pytest.fixture
def parts(monkeypatch):
    log = SimpleNamespace(closed=False, speaker_stops=0, mic_processor=None, references=[])

    class FakeMic:
        def __init__(self, cfg, chunk_samples, processor=None):
            log.mic_processor = processor

        def __enter__(self):
            return FakeSource(np.zeros(512, dtype="float32"))

        def __exit__(self, *exc):
            log.closed = True
            return False

    class FakeSpeaker:
        def __init__(self, cfg, volume=1.0, reference=None):
            log.references.append(reference)

        def stop(self):
            log.speaker_stops += 1

        def hold(self, on):
            pass

        def play(self, samples, rate):
            pass

    class SilentVad:
        chunk_samples = 512

        def reset(self):
            pass

        def probability(self, chunk):
            return 0.0

    pipeline = SimpleNamespace(
        vad=SilentVad(),
        stt=SimpleNamespace(),
        tts=SimpleNamespace(),
        llm=SimpleNamespace(),
        make_segmenter=lambda: SimpleNamespace(
            feed=lambda chunk, speaking: [], reset=lambda: None
        ),
        speculative_stt=lambda: None,
    )
    monkeypatch.setattr(chat_session, "MicSource", FakeMic)
    monkeypatch.setattr(chat_session, "Speaker", FakeSpeaker)
    cfg = load_config(None)
    cfg = cfg.__class__(**{**cfg.__dict__, "backchannel": cfg.backchannel.__class__(**{**cfg.backchannel.__dict__, "provider": "none"})})
    cfg = cfg.__class__(**{**cfg.__dict__, "audio": cfg.audio.__class__(**{**cfg.audio.__dict__, "echo_cancel": False})})
    return cfg, pipeline, log


def test_stop_ends_a_running_session_and_releases_the_devices(parts):
    cfg, pipeline, log = parts
    statuses = []
    session = ChatSession(cfg, pipeline, on_status=statuses.append)
    threading.Timer(0.2, session.stop).start()
    done = threading.Event()
    threading.Thread(target=lambda: (session.run(), done.set()), daemon=True).start()
    assert done.wait(5)
    assert statuses[0] == "listening..."
    assert log.closed
    assert log.speaker_stops >= 1
    assert session.conversation is not None


def test_a_session_stopped_before_it_starts_returns_straight_away(parts):
    cfg, pipeline, log = parts
    session = ChatSession(cfg, pipeline)
    session.stop()
    session.run()
    assert log.closed


def test_save_utterances_writes_each_utterance_and_returns_it(tmp_path):
    utterance = SimpleNamespace(audio=np.full(1600, 0.25, dtype="float32"))
    listen = chat_session.save_utterances(lambda: utterance, str(tmp_path / "out"), 16000)

    assert listen() is utterance
    assert listen() is utterance

    files = sorted((tmp_path / "out").glob("*.wav"))
    assert len(files) == 2
    samples, rate = read_wav(files[0])
    assert rate == 16000
    assert len(samples) == 1600




def test_a_muted_source_hands_over_silence_instead_of_the_mic():
    loud = np.full(4, 0.5, dtype="float32")
    muted = threading.Event()
    source = StoppableSource(FakeSource(loud), threading.Event(), muted)
    assert source.get(None) is loud
    muted.set()
    heard = source.get(None)
    assert heard.shape == loud.shape and not heard.any()
    muted.clear()
    assert source.get(None) is loud


def test_muting_a_session_is_picked_up_by_its_source(parts):
    cfg, pipeline, log = parts
    session = ChatSession(cfg, pipeline)
    session.set_muted(True)
    assert session._muted.is_set()
    session.set_muted(False)
    assert not session._muted.is_set()


def test_echo_cancellation_is_off_unless_the_config_asks_for_it(parts):
    cfg, pipeline, log = parts
    session = ChatSession(cfg, pipeline)
    session.stop()
    session.run()
    assert log.mic_processor is None
    assert log.references == [None]


def test_with_echo_cancellation_the_mic_filters_and_the_speaker_feeds_the_reference(parts, monkeypatch):
    import dataclasses

    cfg, pipeline, log = parts

    class FakeProcessor:
        def __init__(self, sample_rate):
            self.sample_rate = sample_rate

        def push_reference(self, block, rate):
            pass

    monkeypatch.setattr(chat_session, "EchoProcessor", FakeProcessor)
    on = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, echo_cancel=True))
    session = ChatSession(on, pipeline)
    session.stop()
    session.run()
    assert isinstance(log.mic_processor, FakeProcessor)
    assert log.mic_processor.sample_rate == on.audio.sample_rate
    assert log.references == [log.mic_processor.push_reference]
