import wave
from pathlib import Path

import numpy as np

INT16_MAX = 32767


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    mono = samples.reshape(len(samples), -1)[:, 0]
    pcm = (np.clip(mono, -1.0, 1.0) * INT16_MAX).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError("Only 16-bit mono WAV files are supported")
        sample_rate = f.getframerate()
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return pcm.astype("float32") / INT16_MAX, sample_rate
