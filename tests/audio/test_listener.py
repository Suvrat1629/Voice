import numpy as np
import pytest

from voice.audio import listener
from voice.config import TurnConfig, VadConfig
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


def make_segmenter():
    return UtteranceSegmenter(VadConfig(), 512, 16000, SilenceRule(TurnConfig()))


def chunks_for(probabilities):
    return [np.full(512, p, dtype="float32") for p in probabilities]


ONE_UTTERANCE = [0.0] * 5 + [0.9] * 10 + [0.0] * 25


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
