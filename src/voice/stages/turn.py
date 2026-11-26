import numpy as np

from voice.config import TurnConfig
from voice.stages.providers import create_provider


class SilenceRule:
    def __init__(self, cfg: TurnConfig) -> None:
        self._end_silence_ms = cfg.end_silence_ms

    def reset(self) -> None:
        pass

    def is_turn_over(self, audio: np.ndarray, silence_ms: float) -> bool:
        return silence_ms >= self._end_silence_ms


PROVIDERS = {"silence": SilenceRule}


def create_end_of_turn(cfg: TurnConfig):
    return create_provider("end-of-turn", cfg.provider, PROVIDERS, cfg)
