import logging
import threading
import time

import numpy as np
import sounddevice as sd

from voice.audio.routing import choose_device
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
        device=choose_device(cfg.input_device, "input"),
    )
    sd.wait()
    return samples


def play(cfg: AudioConfig, samples: np.ndarray, sample_rate: int | None = None) -> None:
    rate = sample_rate or cfg.sample_rate
    logger.info("Playing %d frames at %d Hz", len(samples), rate)
    sd.play(samples, samplerate=rate, device=choose_device(cfg.output_device, "output"))
    sd.wait()



class Speaker:
    def __init__(self, cfg: AudioConfig, volume: float = 1.0, reference=None) -> None:
        self._cfg = cfg
        self._volume = volume
        self._reference = reference
        self._lock = threading.Lock()
        self._current: threading.Event | None = None
        self._held = threading.Event()

    def play(self, samples: np.ndarray, sample_rate: int | None = None) -> None:
        rate = sample_rate or self._cfg.sample_rate
        data = np.asarray(samples, dtype="float32").reshape(-1, 1) * self._volume
        logger.info("Playing %d frames at %d Hz", len(data), rate)
        cancel = threading.Event()
        finished = threading.Event()
        position = 0

        def tap(outdata) -> None:
            if self._reference is not None:
                self._reference(outdata[:, 0].copy(), rate)

        def callback(outdata, frames, time_info, status) -> None:
            nonlocal position
            if cancel.is_set():
                outdata.fill(0)
                tap(outdata)
                raise sd.CallbackStop
            if self._held.is_set():
                outdata.fill(0)
                tap(outdata)
                return
            chunk = data[position : position + frames]
            outdata[: len(chunk)] = chunk
            outdata[len(chunk) :] = 0
            tap(outdata)
            position += frames
            if position >= len(data):
                raise sd.CallbackStop

        with self._lock:
            self._current = cancel
        stream = sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=choose_device(self._cfg.output_device, "output"),
            callback=callback,
            finished_callback=finished.set,
        )
        try:
            stream.start()
            deadline = time.monotonic() + len(data) / rate + 5
            while not finished.wait(0.05):
                if self._held.is_set():
                    deadline += 0.05
                elif time.monotonic() > deadline:
                    break
        finally:
            stream.close()
            with self._lock:
                if self._current is cancel:
                    self._current = None

    def hold(self, on: bool) -> None:
        if on:
            self._held.set()
        else:
            self._held.clear()

    def stop(self) -> None:
        with self._lock:
            current = self._current
        if current is not None:
            current.set()
        self._held.clear()
