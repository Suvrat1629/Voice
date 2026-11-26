import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice.config import TtsConfig

logger = logging.getLogger(__name__)

PIPER_DOWNLOAD_HINT = (
    "uv run python -m piper.download_voices --download-dir models/piper en_US-lessac-medium"
)
KOKORO_RELEASE_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
KOKORO_DOWNLOAD_HINT = (
    f"download kokoro-v1.0.onnx and voices-v1.0.bin from {KOKORO_RELEASE_URL} into models/kokoro/"
)


class TtsConfigError(Exception):
    pass


@dataclass(frozen=True)
class SpeechChunk:
    samples: np.ndarray
    sample_rate: int


class _Synthesizer:
    def load(self) -> None:
        raise NotImplementedError

    def stream(self, text: str) -> Iterator[SpeechChunk]:
        raise NotImplementedError

    def synthesize(self, text: str) -> SpeechChunk | None:
        start = time.perf_counter()
        chunks = list(self.stream(text))
        if not chunks:
            return None
        rates = {c.sample_rate for c in chunks}
        if len(rates) != 1:
            raise ValueError(f"Voice produced mixed sample rates: {sorted(rates)}")
        speech = SpeechChunk(np.concatenate([c.samples for c in chunks]), rates.pop())
        logger.info(
            "TTS %.2f s of audio in %.2f s",
            len(speech.samples) / speech.sample_rate,
            time.perf_counter() - start,
        )
        return speech


def _default_piper_loader(cfg: TtsConfig):
    from piper import PiperVoice

    path = Path(cfg.piper_voice_path)
    if not path.exists():
        raise TtsConfigError(
            f"Voice file not found: {path}. Download it with: {PIPER_DOWNLOAD_HINT}"
        )
    return PiperVoice.load(str(path))


class PiperTTS(_Synthesizer):
    def __init__(self, cfg: TtsConfig, voice_loader=_default_piper_loader) -> None:
        self._cfg = cfg
        self._voice_loader = voice_loader
        self._voice = None

    def load(self) -> None:
        if self._voice is not None:
            return
        start = time.perf_counter()
        self._voice = self._voice_loader(self._cfg)
        logger.info("Loaded Piper voice in %.1f s", time.perf_counter() - start)

    def stream(self, text: str) -> Iterator[SpeechChunk]:
        if not text.strip():
            return
        self.load()
        for chunk in self._voice.synthesize(text):
            yield SpeechChunk(
                samples=np.asarray(chunk.audio_float_array, dtype="float32"),
                sample_rate=chunk.sample_rate,
            )


def _default_kokoro_loader(cfg: TtsConfig):
    from kokoro_onnx import Kokoro

    for path in (cfg.kokoro_model_path, cfg.kokoro_voices_path):
        if not Path(path).exists():
            raise TtsConfigError(f"Kokoro file not found: {path}. Fix it by: {KOKORO_DOWNLOAD_HINT}")
    return Kokoro(cfg.kokoro_model_path, cfg.kokoro_voices_path)


class KokoroTTS(_Synthesizer):
    def __init__(self, cfg: TtsConfig, model_loader=_default_kokoro_loader) -> None:
        self._cfg = cfg
        self._model_loader = model_loader
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        start = time.perf_counter()
        self._model = self._model_loader(self._cfg)
        logger.info("Loaded Kokoro in %.1f s", time.perf_counter() - start)

    def stream(self, text: str) -> Iterator[SpeechChunk]:
        if not text.strip():
            return
        self.load()
        samples, sample_rate = self._model.create(
            text,
            voice=self._cfg.kokoro_voice,
            speed=self._cfg.kokoro_speed,
            lang=self._cfg.kokoro_lang,
        )
        if len(samples):
            yield SpeechChunk(np.asarray(samples, dtype="float32"), sample_rate)


PROVIDERS = {"kokoro": KokoroTTS, "piper": PiperTTS}


def create_tts(cfg: TtsConfig) -> _Synthesizer:
    try:
        return PROVIDERS[cfg.provider](cfg)
    except KeyError:
        raise TtsConfigError(
            f"Unknown TTS provider {cfg.provider!r}, choose one of {sorted(PROVIDERS)}"
        ) from None
