import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from voice.config import VadConfig

RELEASE_MARGIN = 0.15


@dataclass(frozen=True)
class SpeechStart:
    pass


@dataclass(frozen=True)
class BackchannelCue:
    silence_ms: float


@dataclass(frozen=True)
class PauseDetected:
    audio: np.ndarray
    silence_ms: float


@dataclass(frozen=True)
class PauseCancelled:
    pass


@dataclass(frozen=True)
class UtteranceEnd:
    audio: np.ndarray
    speech_ms: float
    silence_ms: float = 0.0
    decision_s: float = 0.0


Event = SpeechStart | BackchannelCue | PauseDetected | PauseCancelled | UtteranceEnd


class UtteranceSegmenter:
    def __init__(
        self,
        cfg: VadConfig,
        chunk_samples: int,
        sample_rate: int,
        end_of_turn,
        backchannel=None,
        speculate_after_ms: int = 0,
    ) -> None:
        self._chunk_ms = 1000 * chunk_samples / sample_rate
        self._threshold = cfg.threshold
        self._release_threshold = max(cfg.threshold - RELEASE_MARGIN, 0.01)
        self._min_speech_chunks = max(1, round(cfg.min_speech_ms / self._chunk_ms))
        pre_roll_chunks = round(cfg.pre_roll_ms / self._chunk_ms)
        self._end_of_turn = end_of_turn
        self._backchannel = backchannel
        self._speculate_after_ms = speculate_after_ms
        self._recent: deque[np.ndarray] = deque(
            maxlen=pre_roll_chunks + self._min_speech_chunks
        )
        self._reset()

    @property
    def in_speech(self) -> bool:
        return self._speaking

    def _reset(self) -> None:
        self._recent.clear()
        self._buffer: list[np.ndarray] = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._speech_chunks = 0
        self._decision_s = 0.0
        self._speculating = False
        self._end_of_turn.reset()
        if self._backchannel is not None:
            self._backchannel.reset()

    def feed(self, chunk: np.ndarray, probability: float) -> list[Event]:
        if self._speaking:
            return self._feed_speaking(chunk, probability)
        return self._feed_idle(chunk, probability)

    def _feed_idle(self, chunk: np.ndarray, probability: float) -> list[Event]:
        self._recent.append(chunk)
        if probability < self._threshold:
            self._speech_run = 0
            return []

        self._speech_run += 1
        if self._speech_run < self._min_speech_chunks:
            return []

        self._speaking = True
        self._buffer = list(self._recent)
        self._speech_chunks = self._speech_run
        self._silence_run = 0
        return [SpeechStart()]

    def _feed_speaking(self, chunk: np.ndarray, probability: float) -> list[Event]:
        self._buffer.append(chunk)
        if probability >= self._release_threshold:
            self._silence_run = 0
            self._speech_chunks += 1
            if self._speculating:
                self._speculating = False
                return [PauseCancelled()]
            return []

        self._silence_run += 1
        silence_ms = self._silence_run * self._chunk_ms
        audio = np.concatenate(self._buffer)

        started = time.perf_counter()
        turn_over = self._end_of_turn.is_turn_over(audio, silence_ms)
        self._decision_s += time.perf_counter() - started

        if turn_over:
            event = UtteranceEnd(
                audio=audio,
                speech_ms=self._speech_chunks * self._chunk_ms,
                silence_ms=silence_ms,
                decision_s=self._decision_s,
            )
            self._reset()
            return [event]

        events: list[Event] = []
        if (
            self._speculate_after_ms
            and not self._speculating
            and silence_ms >= self._speculate_after_ms
        ):
            self._speculating = True
            events.append(PauseDetected(audio=audio, silence_ms=silence_ms))
        if self._backchannel is not None and self._backchannel.should_backchannel(
            audio, silence_ms
        ):
            events.append(BackchannelCue(silence_ms=silence_ms))
        return events
