import numpy as np
from pysilero_vad import SileroVoiceActivityDetector

SILERO_SAMPLE_RATE = 16000
SILERO_CHUNK_SAMPLES = SileroVoiceActivityDetector.chunk_samples()


class SileroVAD:
    chunk_samples = SILERO_CHUNK_SAMPLES
    sample_rate = SILERO_SAMPLE_RATE

    def __init__(self) -> None:
        self._detector = SileroVoiceActivityDetector()

    def probability(self, chunk: np.ndarray) -> float:
        if chunk.shape != (self.chunk_samples,):
            raise ValueError(
                f"Expected a mono chunk of {self.chunk_samples} samples, got shape {chunk.shape}"
            )
        return float(self._detector.process_samples(chunk.astype("float32").tolist()))

    def reset(self) -> None:
        self._detector.reset()
