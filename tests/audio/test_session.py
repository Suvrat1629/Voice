import threading

import numpy as np
import pytest

from voice.audio import session
from voice.audio.segmenter import UtteranceSegmenter
from voice.audio.session import Listener, MicSource, mic_chunks
from voice.config import AudioConfig, TurnConfig, VadConfig
from voice.errors import InputExhausted
from voice.stages.turn import SilenceRule


class ValueAsProbabilityVad:
    chunk_samples = 512

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def probability(self, chunk):
        return float(chunk[0])


class ChunkSource:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def get(self, timeout=None):
        try:
            return next(self._chunks)
        except StopIteration:
            raise InputExhausted from None


def chunks_for(probabilities):
    return [np.full(512, p, dtype="float32") for p in probabilities]


def make_listener(probabilities, barge_in_ms=400):
    vad = ValueAsProbabilityVad()
    turn_cfg = TurnConfig(barge_in_ms=barge_in_ms)
    listener = Listener(
        ChunkSource(chunks_for(probabilities)),
        vad,
        lambda: UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(turn_cfg)),
        VadConfig(),
        turn_cfg,
        16000,
    )
    return listener, vad


def test_listen_returns_the_first_utterance():
    listener, vad = make_listener([0.0] * 5 + [0.9] * 10 + [0.0] * 25)
    utterance = listener.listen()
    assert utterance.speech_ms > 0
    assert vad.resets == 1


def test_listen_raises_when_the_source_runs_out():
    listener, _ = make_listener([0.0] * 5)
    with pytest.raises(InputExhausted):
        listener.listen()


def test_sustained_speech_is_an_interruption():
    listener, _ = make_listener([0.0] * 10 + [0.9] * 20)
    assert listener.watch_for_interruption(threading.Event()) is True


def test_short_speech_is_not_an_interruption():
    listener, _ = make_listener([0.9] * 5 + [0.0] * 20)
    done = threading.Event()
    threading.Timer(0.3, done.set).start()
    source = listener._source

    class Endless:
        def __init__(self):
            self.inner = source
            self.exhausted = False

        def get(self, timeout=None):
            try:
                return self.inner.get(timeout)
            except InputExhausted:
                done.wait(1)
                return None

    listener._source = Endless()
    assert listener.watch_for_interruption(done) is False


def test_a_short_gap_inside_speech_does_not_reset_it():
    listener, _ = make_listener([0.9] * 7 + [0.0] * 3 + [0.9] * 7)
    assert listener.watch_for_interruption(threading.Event()) is True


def test_a_long_gap_resets_the_speech_count():
    listener, _ = make_listener([0.9] * 8 + [0.0] * 10 + [0.9] * 8 + [0.0] * 10)

    class Ends:
        def __init__(self, inner, done):
            self.inner, self.done = inner, done

        def get(self, timeout=None):
            try:
                return self.inner.get(timeout)
            except InputExhausted:
                self.done.set()
                return None

    done = threading.Event()
    listener._source = Ends(listener._source, done)
    assert listener.watch_for_interruption(done) is False


def test_watch_returns_at_once_when_already_done():
    listener, _ = make_listener([0.9] * 50)
    done = threading.Event()
    done.set()
    assert listener.watch_for_interruption(done) is False


def test_the_interrupting_speech_starts_the_next_utterance():
    probabilities = [0.0] * 10 + [0.9] * 20 + [0.0] * 30
    listener, vad = make_listener(probabilities)
    assert listener.watch_for_interruption(threading.Event()) is True
    utterance = listener.listen()
    assert utterance.speech_ms >= 400
    assert vad.resets == 2


def test_carried_audio_includes_pre_roll_before_the_speech():
    listener, _ = make_listener([0.0] * 10 + [0.9] * 20)
    listener.watch_for_interruption(threading.Event())
    carried = listener._carried
    assert carried[0][0] == 0.0
    assert carried[-1][0] == pytest.approx(0.9)
    assert len(carried) > 13


def test_carried_audio_is_used_only_once():
    listener, _ = make_listener([0.9] * 20 + [0.0] * 40)
    listener.watch_for_interruption(threading.Event())
    listener.listen()
    assert listener._carried == []


def test_chunk_source_raises_when_exhausted():
    source = ChunkSource(chunks_for([0.0]))
    assert source.get() is not None
    with pytest.raises(InputExhausted):
        source.get()


def test_mic_source_returns_queued_chunks_and_none_on_timeout(monkeypatch):
    holder = {}

    class FakeStream:
        def __init__(self, **kwargs):
            holder["kwargs"] = kwargs

        def start(self):
            holder["entered"] = True

        def close(self):
            holder["exited"] = True

    monkeypatch.setattr(session.sd, "InputStream", FakeStream)
    with MicSource(AudioConfig(input_device="pipewire"), 512) as source:
        assert source.get(0.01) is None
        holder["kwargs"]["callback"](np.ones((512, 1), dtype="float32"), 512, None, None)
        chunk = source.get(0.1)
        assert chunk.shape == (512,)
    assert holder["entered"] and holder["exited"]
    assert holder["kwargs"]["device"] == "pipewire"
    assert holder["kwargs"]["blocksize"] == 512


def test_mic_source_drops_chunks_when_full(monkeypatch, caplog):
    class FakeStream:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(session.sd, "InputStream", FakeStream)
    monkeypatch.setattr(session, "MAX_QUEUED_CHUNKS", 2)
    source = MicSource(AudioConfig(), 512)
    for _ in range(4):
        source._on_audio(np.ones((512, 1), dtype="float32"), 512, None, None)
    assert source._pending.qsize() == 2
    assert "dropping a chunk" in caplog.text


def make_checked_listener(probabilities, verdicts, barge_in_ms=400, max_reaction_ms=2000):
    vad = ValueAsProbabilityVad()
    turn_cfg = TurnConfig(barge_in_ms=barge_in_ms, max_reaction_ms=max_reaction_ms)
    calls = []
    holds = []
    queue_of_verdicts = list(verdicts)

    def check(audio):
        calls.append(len(audio))
        return queue_of_verdicts.pop(0)

    listener = Listener(
        ChunkSource(chunks_for(probabilities)),
        vad,
        lambda: UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(turn_cfg)),
        VadConfig(),
        turn_cfg,
        16000,
        is_interruption=check,
        hold=holds.append,
    )
    return listener, calls, holds


def run_until_exhausted(listener):
    done = threading.Event()
    source = listener._source

    class Ends:
        def get(self, timeout=None):
            try:
                return source.get(timeout)
            except InputExhausted:
                done.set()
                return None

    listener._source = Ends()
    return listener.watch_for_interruption(done)


def test_a_genuine_interruption_is_confirmed_by_the_check_and_stays_held():
    listener, calls, holds = make_checked_listener([0.9] * 20, [True])
    assert listener.watch_for_interruption(threading.Event()) is True
    assert len(calls) == 1
    assert holds == [True]


def test_a_reaction_is_ignored_and_the_volume_is_restored():
    listener, calls, holds = make_checked_listener([0.9] * 15 + [0.0] * 10, [False])
    assert run_until_exhausted(listener) is False
    assert len(calls) == 1
    assert holds == [True, False]
    assert listener._carried == []


def test_speech_that_continues_after_a_reaction_is_checked_again():
    listener, calls, holds = make_checked_listener([0.9] * 30, [False, True])
    assert listener.watch_for_interruption(threading.Event()) is True
    assert len(calls) == 2
    assert calls[1] > calls[0]
    assert holds == [True, False, True]


def test_very_long_speech_interrupts_without_asking_again():
    listener, calls, holds = make_checked_listener([0.9] * 100, [False], max_reaction_ms=800)
    assert listener.watch_for_interruption(threading.Event()) is True
    assert len(calls) == 1


def test_short_speech_never_runs_the_check():
    listener, calls, holds = make_checked_listener([0.9] * 5 + [0.0] * 20, [])
    assert run_until_exhausted(listener) is False
    assert calls == [] and holds == []


def test_the_audio_passed_to_the_check_includes_the_pre_roll():
    listener, calls, _ = make_checked_listener([0.0] * 10 + [0.9] * 20, [True])
    listener.watch_for_interruption(threading.Event())
    assert calls[0] > 13 * 512


def test_a_failing_check_restores_the_volume_and_raises():
    listener, calls, holds = make_checked_listener([0.9] * 20, [])
    with pytest.raises(IndexError):
        listener.watch_for_interruption(threading.Event())
    assert holds == [True, False]


class CueRule:
    def reset(self):
        pass

    def should_backchannel(self, audio, silence_ms):
        return 250 <= silence_ms <= 300


def test_listen_passes_backchannel_cues_to_the_callback_and_still_ends_the_turn():
    cues = []
    turn_cfg = TurnConfig()
    listener = Listener(
        ChunkSource(chunks_for([0.0] * 5 + [0.9] * 20 + [0.0] * 40)),
        ValueAsProbabilityVad(),
        lambda: UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(turn_cfg), CueRule()),
        VadConfig(),
        turn_cfg,
        16000,
        on_cue=cues.append,
    )
    utterance = listener.listen()
    assert utterance.speech_ms > 0
    assert len(cues) >= 1
    assert all(250 <= cue.silence_ms <= 300 for cue in cues)


def test_listen_ignores_cues_when_there_is_no_callback():
    turn_cfg = TurnConfig()
    listener = Listener(
        ChunkSource(chunks_for([0.0] * 5 + [0.9] * 20 + [0.0] * 40)),
        ValueAsProbabilityVad(),
        lambda: UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(turn_cfg), CueRule()),
        VadConfig(),
        turn_cfg,
        16000,
    )
    assert listener.listen().speech_ms > 0


def test_listen_passes_pause_events_to_the_callback():
    seen = []
    turn_cfg = TurnConfig()
    listener = Listener(
        ChunkSource(chunks_for([0.0] * 5 + [0.9] * 20 + [0.0] * 8 + [0.9] * 5 + [0.0] * 40)),
        ValueAsProbabilityVad(),
        lambda: UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(turn_cfg), speculate_after_ms=200),
        VadConfig(),
        turn_cfg,
        16000,
        on_pause=seen.append,
    )
    assert listener.listen().speech_ms > 0
    kinds = [type(e).__name__ for e in seen]
    assert kinds[0] == "PauseDetected"
    assert "PauseCancelled" in kinds


def test_listen_reports_every_event_to_the_event_callback():
    from voice.audio.segmenter import SpeechStart, UtteranceEnd

    listener, _ = make_listener([0.0] * 5 + [0.9] * 10 + [0.0] * 25)
    seen = []
    listener._on_event = seen.append
    listener.listen()
    assert isinstance(seen[0], SpeechStart)
    assert isinstance(seen[-1], UtteranceEnd)


def test_the_mic_runs_each_chunk_through_the_echo_processor(monkeypatch):
    from voice.audio import session
    from voice.config import AudioConfig

    class Halver:
        def process(self, chunk):
            return chunk * 0.5

    monkeypatch.setattr(session.sd, "InputStream", lambda **kwargs: object())
    mic = session.MicSource(AudioConfig(), 4, processor=Halver())
    mic._on_audio(np.full((4, 1), 0.8, dtype="float32"), 4, None, None)
    assert np.allclose(mic.get(0.1), 0.4)

    plain = session.MicSource(AudioConfig(), 4)
    plain._on_audio(np.full((4, 1), 0.8, dtype="float32"), 4, None, None)
    assert np.allclose(plain.get(0.1), 0.8)


def test_mic_chunks_yields_what_the_microphone_delivers(monkeypatch):
    holder = {}

    class FakeStream:
        def __init__(self, **kwargs):
            holder["callback"] = kwargs["callback"]

        def start(self):
            pass

        def close(self):
            holder["closed"] = True

    monkeypatch.setattr(session.sd, "InputStream", FakeStream)
    with mic_chunks(AudioConfig(), 512) as chunks:
        holder["callback"](np.arange(512, dtype="float32").reshape(512, 1), 512, None, None)
        chunk = next(chunks)
    assert chunk.shape == (512,) and chunk[10] == 10.0
    assert holder["closed"]
