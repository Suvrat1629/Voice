import logging
import threading
import time

import numpy as np

from voice.audio.segmenter import PauseCancelled, PauseDetected
from voice.stages.stt import Transcript

logger = logging.getLogger(__name__)


class _Job:
    def __init__(self, audio: np.ndarray) -> None:
        self.audio = audio
        self.done = threading.Event()
        self.transcript: Transcript | None = None
        self.error: BaseException | None = None


class SpeculativeSTT:
    def __init__(self, stt, sample_rate: int) -> None:
        self._stt = stt
        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        self._job: _Job | None = None

    def load(self) -> None:
        self._stt.load()

    def on_pause(self, event: PauseDetected | PauseCancelled) -> None:
        if isinstance(event, PauseCancelled):
            self._job = None
            return
        job = _Job(event.audio)
        self._job = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job: _Job) -> None:
        try:
            with self._lock:
                job.transcript = self._stt.transcribe(job.audio, self._sample_rate)
        except BaseException as error:
            job.error = error
        finally:
            job.done.set()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        job, self._job = self._job, None
        started = time.perf_counter()
        if job is not None and self._is_prefix(job.audio, audio):
            job.done.wait()
            if job.error is None and job.transcript is not None:
                waited = time.perf_counter() - started
                logger.info("Used the transcript started during the pause, waited %.2f s", waited)
                return Transcript(
                    text=job.transcript.text,
                    audio_s=len(audio) / sample_rate,
                    elapsed_s=waited,
                )
        with self._lock:
            return self._stt.transcribe(audio, sample_rate)

    @staticmethod
    def _is_prefix(prefix: np.ndarray, audio: np.ndarray) -> bool:
        return len(audio) >= len(prefix) and np.array_equal(audio[: len(prefix)], prefix)
