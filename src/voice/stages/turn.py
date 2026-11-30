import numpy as np

from voice.config import TurnConfig
from voice.stages.providers import create_provider
from voice.stages.smart_turn import SmartTurnModel


class SilenceRule:
    def __init__(self, cfg: TurnConfig) -> None:
        self._end_silence_ms = cfg.end_silence_ms

    def reset(self) -> None:
        pass

    def is_turn_over(self, audio: np.ndarray, silence_ms: float) -> bool:
        return silence_ms >= self._end_silence_ms


class SmartTurn:
    def __init__(self, cfg: TurnConfig, model=None) -> None:
        self._model = model or SmartTurnModel(cfg.smart_turn_model)
        self._threshold = cfg.smart_turn_threshold
        self._checks = sorted(cfg.smart_turn_checks_ms)
        self._max_silence_ms = cfg.smart_turn_max_silence_ms
        self._next_check = 0

    def reset(self) -> None:
        self._next_check = 0

    def is_turn_over(self, audio: np.ndarray, silence_ms: float) -> bool:
        if silence_ms >= self._max_silence_ms:
            return True
        if self._next_check < len(self._checks) and silence_ms >= self._checks[self._next_check]:
            self._next_check += 1
            return self._model.probability(audio) >= self._threshold
        return False


PROVIDERS = {"silence": SilenceRule, "smart-turn": SmartTurn}


def create_end_of_turn(cfg: TurnConfig):
    return create_provider("end-of-turn", cfg.provider, PROVIDERS, cfg)
