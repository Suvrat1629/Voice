from collections.abc import Callable, Iterable, Iterator

import numpy as np

from voice.errors import InputExhausted
from voice.audio.segmenter import (
    Event,
    PauseCancelled,
    PauseDetected,
    UtteranceEnd,
    UtteranceSegmenter,
)

def wav_chunks(
    samples: np.ndarray, chunk_samples: int, sample_rate: int, trailing_silence_s: float = 2.0
) -> Iterator[np.ndarray]:
    mono = np.asarray(samples, dtype="float32").reshape(len(samples), -1)[:, 0]
    padded = np.concatenate([mono, np.zeros(int(trailing_silence_s * sample_rate), dtype="float32")])
    remainder = len(padded) % chunk_samples
    if remainder:
        padded = np.concatenate([padded, np.zeros(chunk_samples - remainder, dtype="float32")])
    for start in range(0, len(padded), chunk_samples):
        yield padded[start : start + chunk_samples].copy()


def detect_events(
    chunks: Iterable[np.ndarray], vad, segmenter: UtteranceSegmenter
) -> Iterator[Event]:
    for chunk in chunks:
        probability = vad.probability(chunk)
        yield from segmenter.feed(chunk, probability)


def utterances_from_chunks(
    chunks: Iterable[np.ndarray], vad, segmenter: UtteranceSegmenter, on_pause=None
) -> Callable[[], UtteranceEnd]:
    events = detect_events(chunks, vad, segmenter)

    def listen() -> UtteranceEnd:
        for event in events:
            if isinstance(event, UtteranceEnd):
                return event
            if on_pause is not None and isinstance(event, (PauseDetected, PauseCancelled)):
                on_pause(event)
        raise InputExhausted

    return listen
