import logging

import numpy as np
import sounddevice as sd

from voice.config import AudioConfig

logger = logging.getLogger(__name__)


def record(cfg: AudioConfig, seconds: float) -> np.ndarray:
    frames = int(seconds * cfg.sample_rate)
    logger.info("Recording %.1f s at %d Hz", seconds, cfg.sample_rate)
    samples = sd.rec(
        frames,
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        device=cfg.input_device,
    )
    sd.wait()
    return samples


def play(cfg: AudioConfig, samples: np.ndarray, sample_rate: int | None = None) -> None:
    rate = sample_rate or cfg.sample_rate
    logger.info("Playing %d frames at %d Hz", len(samples), rate)
    sd.play(samples, samplerate=rate, device=cfg.output_device)
    sd.wait()


def stop() -> None:
    sd.stop()
