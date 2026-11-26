from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class VAD(Protocol):
    chunk_samples: int
    sample_rate: int

    def probability(self, chunk: np.ndarray) -> float: ...

    def reset(self) -> None: ...


@runtime_checkable
class STT(Protocol):
    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray, sample_rate: int): ...


@runtime_checkable
class EndOfTurn(Protocol):
    def reset(self) -> None: ...

    def is_turn_over(self, audio: np.ndarray, silence_ms: float) -> bool: ...


@runtime_checkable
class Backchannel(Protocol):
    def reset(self) -> None: ...

    def should_backchannel(self, audio: np.ndarray, silence_ms: float) -> bool: ...


@runtime_checkable
class LLM(Protocol):
    def load(self) -> None: ...

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]: ...

    def reply(self, messages: list[dict[str, str]]): ...


@runtime_checkable
class TTS(Protocol):
    def load(self) -> None: ...

    def stream(self, text: str) -> Iterator: ...

    def synthesize(self, text: str): ...
