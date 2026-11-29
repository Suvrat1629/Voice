import logging
import queue
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

import numpy as np
import sounddevice as sd

from voice.config import AudioConfig
from voice.errors import InputExhausted
from voice.audio.segmenter import (
    Event,
    PauseCancelled,
    PauseDetected,
    UtteranceEnd,
    UtteranceSegmenter,
)

logger = logging.getLogger(__name__)

MAX_QUEUED_CHUNKS = 500


@contextmanager
def mic_chunks(cfg: AudioConfig, chunk_samples: int) -> Iterator[Iterator[np.ndarray]]:
    pending: queue.Queue[np.ndarray] = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)

    def on_audio(indata, frames, time_info, status) -> None:
        if status:
            logger.warning("Audio input status: %s", status)
        try:
            pending.put_nowait(indata[:, 0].copy())
        except queue.Full:
            logger.warning("Audio queue full, dropping a chunk")

    def generate() -> Iterator[np.ndarray]:
        while True:
            yield pending.get()

    with sd.InputStream(
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        blocksize=chunk_samples,
        device=cfg.input_device,
        callback=on_audio,
    ):
        yield generate()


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


def listen_for_utterance(
    cfg: AudioConfig, vad, make_segmenter: Callable[[], UtteranceSegmenter]
) -> UtteranceEnd:
    vad.reset()
    segmenter = make_segmenter()
    with mic_chunks(cfg, vad.chunk_samples) as chunks:
        for event in detect_events(chunks, vad, segmenter):
            if isinstance(event, UtteranceEnd):
                return event
    raise InputExhausted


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
