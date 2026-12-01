import logging
import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import sounddevice as sd

from voice.audio.listener import detect_events
from voice.audio.routing import choose_device
from voice.audio.segmenter import (
    BackchannelCue,
    PauseCancelled,
    PauseDetected,
    UtteranceEnd,
    UtteranceSegmenter,
)
from voice.config import AudioConfig, TurnConfig, VadConfig
from voice.errors import InputExhausted

logger = logging.getLogger(__name__)

MAX_QUEUED_CHUNKS = 1000
QUIET_CHUNKS_ALLOWED = 5
POLL_S = 0.5


class MicSource:
    def __init__(self, cfg: AudioConfig, chunk_samples: int, processor=None) -> None:
        self._processor = processor
        self._pending: queue.Queue[np.ndarray] = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)
        self._stream = sd.InputStream(
            samplerate=cfg.sample_rate,
            channels=cfg.channels,
            dtype="float32",
            blocksize=chunk_samples,
            device=choose_device(cfg.input_device, "input"),
            callback=self._on_audio,
        )

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if status:
            logger.warning("Audio input status: %s", status)
        chunk = indata[:, 0].copy()
        if self._processor is not None:
            chunk = self._processor.process(chunk)
        try:
            self._pending.put_nowait(chunk)
        except queue.Full:
            logger.warning("Audio queue full, dropping a chunk")

    def __enter__(self) -> "MicSource":
        self._stream.start()
        return self

    def __exit__(self, *exc) -> bool:
        self._stream.close()
        return False

    def get(self, timeout: float | None = None) -> np.ndarray | None:
        try:
            return self._pending.get(timeout=timeout)
        except queue.Empty:
            return None


@contextmanager
def mic_chunks(cfg: AudioConfig, chunk_samples: int) -> Iterator[Iterator[np.ndarray]]:
    def generate() -> Iterator[np.ndarray]:
        while True:
            chunk = source.get(POLL_S)
            if chunk is not None:
                yield chunk

    with MicSource(cfg, chunk_samples) as source:
        yield generate()


class Listener:
    def __init__(
        self,
        source,
        vad,
        make_segmenter: Callable[[], UtteranceSegmenter],
        vad_cfg: VadConfig,
        turn_cfg: TurnConfig,
        sample_rate: int,
        is_interruption: Callable[[np.ndarray], bool] | None = None,
        hold: Callable[[bool], None] | None = None,
        on_cue: Callable[[BackchannelCue], None] | None = None,
        on_pause: Callable[[PauseDetected | PauseCancelled], None] | None = None,
        on_event: Callable[[object], None] | None = None,
    ) -> None:
        self._source = source
        self._vad = vad
        self._make_segmenter = make_segmenter
        self._threshold = vad_cfg.threshold
        self._chunk_ms = vad.chunk_samples * 1000 / sample_rate
        self._pre_roll_chunks = max(1, round(vad_cfg.pre_roll_ms / self._chunk_ms))
        self._barge_in_ms = turn_cfg.barge_in_ms
        self._max_reaction_ms = turn_cfg.max_reaction_ms
        self._is_interruption = is_interruption
        self._hold = hold or (lambda on: None)
        self._on_cue = on_cue
        self._on_pause = on_pause
        self._on_event = on_event
        self._carried: list[np.ndarray] = []

    def _stream(self) -> Iterator[np.ndarray]:
        carried, self._carried = self._carried, []
        yield from carried
        while True:
            chunk = self._source.get(None)
            if chunk is not None:
                yield chunk

    def listen(self) -> UtteranceEnd:
        self._vad.reset()
        segmenter = self._make_segmenter()
        for event in detect_events(self._stream(), self._vad, segmenter):
            if self._on_event is not None:
                self._on_event(event)
            if isinstance(event, UtteranceEnd):
                return event
            if isinstance(event, BackchannelCue) and self._on_cue is not None:
                self._on_cue(event)
            if isinstance(event, (PauseDetected, PauseCancelled)) and self._on_pause is not None:
                self._on_pause(event)
        raise InputExhausted

    def _confirm(self, run: list[np.ndarray], speech_ms: float) -> bool:
        if self._is_interruption is None or speech_ms >= self._max_reaction_ms:
            return True
        self._hold(True)
        try:
            genuine = self._is_interruption(np.concatenate(run))
        except BaseException:
            self._hold(False)
            raise
        if not genuine:
            self._hold(False)
        return genuine

    def watch_for_interruption(self, done: threading.Event) -> bool:
        self._vad.reset()
        idle: deque[np.ndarray] = deque(maxlen=self._pre_roll_chunks)
        run: list[np.ndarray] = []
        speech_ms = 0.0
        quiet = 0
        next_check_ms = self._barge_in_ms
        while not done.is_set():
            chunk = self._source.get(0.05)
            if chunk is None:
                continue
            speaking = self._vad.probability(chunk) >= self._threshold
            if not run:
                if not speaking:
                    idle.append(chunk)
                    continue
                run = [*idle, chunk]
                speech_ms = self._chunk_ms
                quiet = 0
                next_check_ms = self._barge_in_ms
            elif speaking:
                run.append(chunk)
                speech_ms += self._chunk_ms
                quiet = 0
            else:
                run.append(chunk)
                quiet += 1
                if quiet > QUIET_CHUNKS_ALLOWED:
                    run = []
                    speech_ms = 0.0
                    idle.clear()
                continue
            if speech_ms < next_check_ms:
                continue
            if self._confirm(run, speech_ms):
                self._carried = run
                logger.info("Interruption detected after %.0f ms of speech", speech_ms)
                return True
            next_check_ms = speech_ms + self._barge_in_ms
        return False
