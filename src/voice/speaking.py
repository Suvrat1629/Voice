import logging
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

logger = logging.getLogger(__name__)

BOUNDARY = re.compile(r"([.!?]+[\"')\]]*)(\s+)")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e"}
MIN_SENTENCE_CHARS = 5


def _find_boundary(text: str):
    for match in BOUNDARY.finditer(text):
        words = text[: match.start()].split()
        word = words[-1].lower().strip("\"'([") if words else ""
        if match.group(1).startswith(".") and (
            word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())
        ):
            continue
        return match
    return None


def split_sentences(
    deltas: Iterable[str], min_chars: int = MIN_SENTENCE_CHARS
) -> Iterator[str]:
    buffer = ""
    held = ""
    for delta in deltas:
        buffer += delta
        while True:
            match = _find_boundary(buffer)
            if match is None:
                break
            sentence = buffer[: match.end(1)]
            buffer = buffer[match.end() :]
            candidate = f"{held} {sentence}".strip() if held else sentence.strip()
            if len(candidate) < min_chars:
                held = candidate
                continue
            held = ""
            yield candidate
    tail = f"{held} {buffer}".strip() if held else buffer.strip()
    if tail:
        yield tail


class SequentialPlayer:
    def __init__(self, play: Callable, stop: Callable[[], None] | None = None) -> None:
        self._play = play
        self._stop_playback = stop
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._error: BaseException | None = None
        self._aborted = threading.Event()
        self._lock = threading.Lock()
        self._completed: list[str] = []
        self._current: tuple[str, float, float] | None = None
        self._interrupted_at: float | None = None
        self.first_audio_at: float | None = None

    def start(self) -> None:
        self._thread.start()

    def submit(self, samples, sample_rate: int, text: str = "") -> None:
        self._queue.put((samples, sample_rate, text, len(samples) / sample_rate))

    def finish(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def interrupt(self) -> None:
        with self._lock:
            if self._interrupted_at is None:
                self._interrupted_at = time.perf_counter()
        self._aborted.set()
        self._queue.put(None)
        while self._thread.is_alive():
            if self._stop_playback is not None:
                self._stop_playback()
            self._thread.join(timeout=0.02)

    def abort(self) -> None:
        self.interrupt()

    @property
    def interrupted(self) -> bool:
        return self._interrupted_at is not None

    def heard_text(self) -> str:
        with self._lock:
            parts = list(self._completed)
            current = self._current
            interrupted_at = self._interrupted_at
        if current is not None and interrupted_at is not None:
            text, duration, started = current
            fraction = min(1.0, max(0.0, (interrupted_at - started) / duration)) if duration else 0
            words = text.split()
            heard = words[: int(len(words) * fraction)]
            if heard:
                parts.append(" ".join(heard))
        return " ".join(part for part in parts if part)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._aborted.is_set() or self._error is not None:
                continue
            samples, rate, text, duration = item
            now = time.perf_counter()
            with self._lock:
                self._current = (text, duration, now)
            if self.first_audio_at is None:
                self.first_audio_at = now
            try:
                self._play(samples, rate)
            except BaseException as error:
                self._error = error
            with self._lock:
                if not self._aborted.is_set():
                    self._completed.append(text)
                    self._current = None


_DONE = object()


class _ReplyProducer(threading.Thread):
    def __init__(self, llm, messages, sentences: queue.Queue, stop: threading.Event) -> None:
        super().__init__(daemon=True)
        self._llm = llm
        self._messages = messages
        self._sentences = sentences
        self._stop_requested = stop
        self.parts: list[str] = []
        self.first_token_s: float | None = None
        self.total_s = 0.0
        self.error: BaseException | None = None

    def run(self) -> None:
        start = time.perf_counter()

        def deltas() -> Iterator[str]:
            for delta in self._llm.stream(self._messages):
                if self._stop_requested.is_set():
                    return
                if self.first_token_s is None:
                    self.first_token_s = time.perf_counter() - start
                self.parts.append(delta)
                yield delta

        try:
            for sentence in split_sentences(deltas()):
                self._sentences.put(sentence)
        except BaseException as error:
            self.error = error
        finally:
            self.total_s = time.perf_counter() - start
            self._sentences.put(_DONE)


@dataclass(frozen=True)
class StreamedReply:
    text: str
    heard_text: str
    interrupted: bool
    first_token_s: float | None
    llm_total_s: float
    tts_s: float
    sentences: int
    first_audio_at: float | None


def speak_stream(
    llm,
    tts,
    play: Callable,
    messages: list[dict[str, str]],
    cancel: threading.Event | None = None,
    stop_playback: Callable[[], None] | None = None,
) -> StreamedReply:
    cancel = cancel if cancel is not None else threading.Event()
    sentences: queue.Queue = queue.Queue()
    stop = threading.Event()
    finished = threading.Event()
    player = SequentialPlayer(play, stop_playback)
    producer = _ReplyProducer(llm, messages, sentences, stop)

    def watch_for_cancel() -> None:
        while not finished.is_set():
            if cancel.wait(0.01):
                stop.set()
                player.interrupt()
                sentences.put(_DONE)
                return

    watcher = threading.Thread(target=watch_for_cancel, daemon=True)
    player.start()
    producer.start()
    watcher.start()

    tts_s = 0.0
    spoken = 0
    try:
        while not cancel.is_set():
            sentence = sentences.get()
            if sentence is _DONE or cancel.is_set():
                break
            started = time.perf_counter()
            speech = tts.synthesize(sentence)
            tts_s += time.perf_counter() - started
            if speech is not None and not cancel.is_set():
                player.submit(speech.samples, speech.sample_rate, sentence)
                spoken += 1
    except BaseException:
        stop.set()
        finished.set()
        player.abort()
        raise

    if not cancel.is_set():
        producer.join()
        player.finish()
    finished.set()
    interrupted = player.interrupted or cancel.is_set()
    if interrupted:
        stop.set()
        player.interrupt()
        text = "".join(producer.parts).strip()
        heard = player.heard_text()
        logger.info("Interrupted after hearing %r of %r", heard, text)
        return StreamedReply(
            text=text,
            heard_text=heard,
            interrupted=True,
            first_token_s=producer.first_token_s,
            llm_total_s=producer.total_s,
            tts_s=tts_s,
            sentences=spoken,
            first_audio_at=player.first_audio_at,
        )

    if producer.error is not None:
        raise producer.error

    text = "".join(producer.parts).strip()
    logger.info(
        "LLM first token %s, total %.2f s: %r",
        "n/a" if producer.first_token_s is None else f"{producer.first_token_s:.2f} s",
        producer.total_s,
        text,
    )
    return StreamedReply(
        text=text,
        heard_text=text,
        interrupted=False,
        first_token_s=producer.first_token_s,
        llm_total_s=producer.total_s,
        tts_s=tts_s,
        sentences=spoken,
        first_audio_at=player.first_audio_at,
    )
