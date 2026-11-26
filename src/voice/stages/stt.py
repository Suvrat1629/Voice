import logging
import time
from dataclasses import dataclass

import numpy as np

from voice.config import SttConfig
from voice.stages.providers import create_provider

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Transcript:
    text: str
    audio_s: float
    elapsed_s: float


def _default_model_factory(cfg: SttConfig):
    from faster_whisper import WhisperModel

    return WhisperModel(cfg.model, device=cfg.device, compute_type=cfg.compute_type)


class FasterWhisperSTT:
    def __init__(self, cfg: SttConfig, model_factory=_default_model_factory) -> None:
        self._cfg = cfg
        self._model_factory = model_factory
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        start = time.perf_counter()
        self._model = self._model_factory(self._cfg)
        logger.info(
            "Loaded STT model %s in %.1f s", self._cfg.model, time.perf_counter() - start
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != WHISPER_SAMPLE_RATE:
            raise ValueError(f"Whisper needs {WHISPER_SAMPLE_RATE} Hz audio, got {sample_rate}")
        self.load()

        mono = np.asarray(audio, dtype="float32").reshape(len(audio), -1)[:, 0]
        start = time.perf_counter()
        segments, _info = self._model.transcribe(
            mono,
            language=self._cfg.language,
            beam_size=self._cfg.beam_size,
            initial_prompt=self._cfg.initial_prompt,
            condition_on_previous_text=self._cfg.condition_on_previous_text,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        elapsed = time.perf_counter() - start

        transcript = Transcript(
            text=text, audio_s=len(mono) / sample_rate, elapsed_s=elapsed
        )
        logger.info(
            "STT %.2f s of audio in %.2f s: %r",
            transcript.audio_s,
            transcript.elapsed_s,
            transcript.text,
        )
        return transcript


PROVIDERS = {"faster-whisper": FasterWhisperSTT}


def create_stt(cfg: SttConfig):
    return create_provider("STT", cfg.provider, PROVIDERS, cfg)
