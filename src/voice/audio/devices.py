import logging
import threading

import numpy as np
import sounddevice as sd

from voice.config import AudioConfig

logger = logging.getLogger(__name__)

DUCKED_GAIN = 0.1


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



class Speaker:
    def __init__(self, cfg: AudioConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._current: threading.Event | None = None
        self._gain = 1.0

    def play(self, samples: np.ndarray, sample_rate: int | None = None) -> None:
        rate = sample_rate or self._cfg.sample_rate
        data = np.asarray(samples, dtype="float32").reshape(-1, 1)
        logger.info("Playing %d frames at %d Hz", len(data), rate)
        cancel = threading.Event()
        finished = threading.Event()
        position = 0

        def callback(outdata, frames, time_info, status) -> None:
            nonlocal position
            if cancel.is_set():
                outdata.fill(0)
                raise sd.CallbackStop
            chunk = data[position : position + frames] * self._gain
            outdata[: len(chunk)] = chunk
            outdata[len(chunk) :] = 0
            position += frames
            if position >= len(data):
                raise sd.CallbackStop

        with self._lock:
            self._current = cancel
        stream = sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=self._cfg.output_device,
            callback=callback,
            finished_callback=finished.set,
        )
        try:
            stream.start()
            finished.wait(len(data) / rate + 5)
        finally:
            stream.close()
            with self._lock:
                if self._current is cancel:
                    self._current = None

    def duck(self, on: bool) -> None:
        self._gain = DUCKED_GAIN if on else 1.0

    def stop(self) -> None:
        with self._lock:
            current = self._current
        if current is not None:
            current.set()
        self._gain = 1.0
