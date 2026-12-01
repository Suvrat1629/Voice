import threading

import numpy as np

from voice.errors import ConfigError

FRAME_MS = 10
MAX_REFERENCE_S = 2.0
PCM_SCALE = 32768.0


class EchoCancelError(ConfigError):
    pass


def to_pcm(samples: np.ndarray) -> np.ndarray:
    return np.clip(samples * PCM_SCALE, -PCM_SCALE, PCM_SCALE - 1).astype(np.int16)


class LinearResampler:
    def __init__(self, in_rate: int, out_rate: int) -> None:
        self._step = in_rate / out_rate
        self._pass = in_rate == out_rate
        self._buffer = np.zeros(0, dtype=np.float32)
        self._position = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32)
        if self._pass:
            return block
        buffer = np.concatenate([self._buffer, block])
        if len(buffer) < 2 or self._position > len(buffer) - 1:
            self._buffer = buffer
            return np.zeros(0, dtype=np.float32)
        count = int((len(buffer) - 1 - self._position) / self._step) + 1
        positions = self._position + np.arange(count) * self._step
        out = np.interp(positions, np.arange(len(buffer)), buffer).astype(np.float32)
        end = self._position + count * self._step
        consumed = min(int(end), len(buffer))
        self._buffer = buffer[consumed:]
        self._position = end - consumed
        return out


def _default_canceller(sample_rate: int):
    try:
        from pywebrtc_audio import EchoCanceller
    except ImportError:
        raise EchoCancelError(
            "Echo cancellation needs the pywebrtc-audio package. Install it with: uv sync"
        ) from None
    return EchoCanceller(sample_rate, 1, 0)


class EchoProcessor:
    def __init__(self, sample_rate: int = 16000, canceller=None) -> None:
        self._rate = sample_rate
        self._frame = sample_rate * FRAME_MS // 1000
        self._canceller = canceller or _default_canceller(sample_rate)
        self._pending = np.zeros(0, dtype=np.float32)
        self._ready = np.zeros(self._frame, dtype=np.float32)
        self._reference = np.zeros(0, dtype=np.int16)
        self._lock = threading.Lock()
        self._resamplers: dict[int, LinearResampler] = {}

    def push_reference(self, block: np.ndarray, rate: int) -> None:
        resampler = self._resamplers.get(rate)
        if resampler is None:
            resampler = self._resamplers[rate] = LinearResampler(rate, self._rate)
        pcm = to_pcm(resampler.process(block))
        limit = int(MAX_REFERENCE_S * self._rate)
        with self._lock:
            self._reference = np.concatenate([self._reference, pcm])[-limit:]

    def _next_reference(self) -> np.ndarray:
        with self._lock:
            taken, self._reference = self._reference[: self._frame], self._reference[self._frame :]
        if len(taken) < self._frame:
            taken = np.concatenate([taken, np.zeros(self._frame - len(taken), dtype=np.int16)])
        return taken

    def process(self, chunk: np.ndarray) -> np.ndarray:
        samples = np.concatenate([self._pending, np.asarray(chunk, dtype=np.float32)])
        frames = len(samples) // self._frame
        cleaned = []
        for i in range(frames):
            near = to_pcm(samples[i * self._frame : (i + 1) * self._frame])
            out = self._canceller.process(near, self._next_reference())
            cleaned.append(np.asarray(out, dtype=np.float32) / PCM_SCALE)
        self._pending = samples[frames * self._frame :]
        self._ready = np.concatenate([self._ready, *cleaned])
        result, self._ready = self._ready[: len(chunk)], self._ready[len(chunk) :]
        return result
