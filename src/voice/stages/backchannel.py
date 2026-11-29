import functools
import time
from collections.abc import Callable

import numpy as np

from voice.config import BackchannelConfig
from voice.stages.providers import create_provider

ENERGY_WINDOW_MS = 300
ENERGY_BASELINE_MS = 600


class NoBackchannel:
    def __init__(self, cfg: BackchannelConfig, sample_rate: int = 16000) -> None:
        pass

    def reset(self) -> None:
        pass

    def should_backchannel(self, audio: np.ndarray, silence_ms: float) -> bool:
        return False


def _rms(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype="float64"))))


class PauseEnergyRule:
    def __init__(
        self,
        cfg: BackchannelConfig,
        sample_rate: int = 16000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._sample_rate = sample_rate
        self._clock = clock
        self._last_at: float | None = None
        self.reset()

    def reset(self) -> None:
        self._fired = False
        self._previous_silence_ms = 0.0

    def _is_falling(self, speech: np.ndarray) -> bool:
        window = int(ENERGY_WINDOW_MS * self._sample_rate / 1000)
        baseline = int(ENERGY_BASELINE_MS * self._sample_rate / 1000)
        if len(speech) < window + baseline:
            return False
        recent = _rms(speech[-window:])
        earlier = _rms(speech[-(window + baseline) : -window])
        if earlier == 0.0:
            return False
        return recent / earlier < self._cfg.falling_ratio

    def should_backchannel(self, audio: np.ndarray, silence_ms: float) -> bool:
        if silence_ms < self._previous_silence_ms:
            self._fired = False
        self._previous_silence_ms = silence_ms

        if self._fired or not self._cfg.min_pause_ms <= silence_ms <= self._cfg.max_pause_ms:
            return False

        silence_samples = int(silence_ms * self._sample_rate / 1000)
        speech = audio[: max(len(audio) - silence_samples, 0)]
        if len(speech) * 1000 / self._sample_rate < self._cfg.min_speech_ms:
            return False

        now = self._clock()
        if self._last_at is not None and now - self._last_at < self._cfg.min_gap_s:
            return False
        if self._is_falling(speech):
            return False

        self._fired = True
        self._last_at = now
        return True


PROVIDERS = {"none": NoBackchannel, "pause": PauseEnergyRule}


def create_backchannel(cfg: BackchannelConfig, sample_rate: int = 16000):
    registry = {
        name: functools.partial(cls, sample_rate=sample_rate) for name, cls in PROVIDERS.items()
    }
    return create_provider("backchannel", cfg.provider, registry, cfg)
