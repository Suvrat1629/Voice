import numpy as np
import pytest

from voice.config import VadConfig
from voice.segmenter import SpeechStart, UtteranceEnd, UtteranceSegmenter

CHUNK = 512
RATE = 16000
CHUNK_MS = 32


def make_segmenter(**overrides):
    cfg = VadConfig(**{**VadConfig().__dict__, **overrides})
    return UtteranceSegmenter(cfg, CHUNK, RATE)


def chunk(value=0.0):
    return np.full(CHUNK, value, dtype="float32")


def run(segmenter, probabilities, values=None):
    events = []
    for i, p in enumerate(probabilities):
        value = values[i] if values is not None else p
        events.extend(segmenter.feed(chunk(value), p))
    return events


def test_silence_produces_no_events():
    assert run(make_segmenter(), [0.0] * 100) == []


def test_blip_shorter_than_min_speech_is_ignored():
    assert run(make_segmenter(), [0.0] * 5 + [0.9, 0.9] + [0.0] * 50) == []


def test_speech_start_fires_after_min_speech_chunks():
    segmenter = make_segmenter()
    events = run(segmenter, [0.9, 0.9])
    assert events == []
    events = run(segmenter, [0.9])
    assert events == [SpeechStart()]
    assert segmenter.in_speech


def test_utterance_ends_after_end_silence():
    segmenter = make_segmenter()
    events = run(segmenter, [0.9] * 10 + [0.0] * 21)
    assert [type(e) for e in events] == [SpeechStart]
    events = run(segmenter, [0.0])
    assert [type(e) for e in events] == [UtteranceEnd]
    assert not segmenter.in_speech


def test_short_pause_does_not_split_utterance():
    probabilities = [0.9] * 5 + [0.0] * 10 + [0.9] * 5 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    ends = [e for e in events if isinstance(e, UtteranceEnd)]
    starts = [e for e in events if isinstance(e, SpeechStart)]
    assert len(starts) == 1
    assert len(ends) == 1


def test_audio_includes_pre_roll_speech_and_trailing_silence():
    probabilities = [0.0] * 10 + [0.9] * 10 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    end = events[-1]
    assert isinstance(end, UtteranceEnd)
    assert len(end.audio) == (6 + 10 + 22) * CHUNK


def test_pre_roll_is_capped():
    probabilities = [0.0] * 100 + [0.9] * 3 + [0.0] * 22
    end = run(make_segmenter(), probabilities)[-1]
    assert len(end.audio) == (6 + 3 + 22) * CHUNK


def test_pre_roll_keeps_the_chunks_just_before_speech():
    values = [0.1] * 20 + [0.2] * 3 + [0.3] * 3 + [0.0] * 22
    probabilities = [0.0] * 20 + [0.9] * 3 + [0.9] * 3 + [0.0] * 22
    end = run(make_segmenter(), probabilities, values)[-1]
    assert end.audio[0] == pytest.approx(0.1)
    assert end.audio[6 * CHUNK] == pytest.approx(0.2)


def test_speech_ms_excludes_trailing_silence():
    probabilities = [0.9] * 10 + [0.0] * 22
    end = run(make_segmenter(), probabilities)[-1]
    assert end.speech_ms == pytest.approx(10 * CHUNK_MS)


def test_mid_probability_does_not_start_speech():
    assert run(make_segmenter(), [0.4] * 50) == []


def test_mid_probability_keeps_speech_going():
    probabilities = [0.9] * 5 + [0.4] * 40 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    end = [e for e in events if isinstance(e, UtteranceEnd)][0]
    assert len(end.audio) >= (5 + 40) * CHUNK


def test_second_utterance_after_first():
    one = [0.9] * 5 + [0.0] * 22
    events = run(make_segmenter(), one + [0.0] * 5 + one)
    assert [type(e) for e in events] == [SpeechStart, UtteranceEnd] * 2


def test_second_utterance_does_not_contain_first():
    segmenter = make_segmenter()
    run(segmenter, [0.9] * 5 + [0.0] * 22, values=[0.7] * 5 + [0.0] * 22)
    events = run(segmenter, [0.9] * 5 + [0.0] * 22, values=[0.5] * 5 + [0.0] * 22)
    end = events[-1]
    assert not np.any(np.isclose(end.audio, 0.7))


def test_custom_end_silence_changes_when_utterance_ends():
    segmenter = make_segmenter(end_silence_ms=320)
    events = run(segmenter, [0.9] * 5 + [0.0] * 10)
    assert isinstance(events[-1], UtteranceEnd)
