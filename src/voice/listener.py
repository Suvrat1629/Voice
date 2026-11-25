import logging
import queue
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import numpy as np
import sounddevice as sd

from voice.config import AudioConfig
from voice.segmenter import Event, UtteranceSegmenter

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


def detect_events(
    chunks: Iterable[np.ndarray], vad, segmenter: UtteranceSegmenter
) -> Iterator[Event]:
    for chunk in chunks:
        probability = vad.probability(chunk)
        yield from segmenter.feed(chunk, probability)
