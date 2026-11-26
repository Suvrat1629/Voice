import numpy as np

from voice.config import BackchannelConfig
from voice.stages.providers import create_provider


class NoBackchannel:
    def __init__(self, cfg: BackchannelConfig) -> None:
        pass

    def reset(self) -> None:
        pass

    def should_backchannel(self, audio: np.ndarray, silence_ms: float) -> bool:
        return False


PROVIDERS = {"none": NoBackchannel}


def create_backchannel(cfg: BackchannelConfig):
    return create_provider("backchannel", cfg.provider, PROVIDERS, cfg)
