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
    def __init__(self, play: Callable) -> None:
        self._play = play
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._error: BaseException | None = None
        self._aborted = threading.Event()
        self.first_audio_at: float | None = None

    def start(self) -> None:
        self._thread.start()

    def submit(self, samples, sample_rate: int) -> None:
        self._queue.put((samples, sample_rate))

    def finish(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def abort(self) -> None:
        self._aborted.set()
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._aborted.is_set() or self._error is not None:
                continue
            if self.first_audio_at is None:
                self.first_audio_at = time.perf_counter()
            try:
                self._play(*item)
            except BaseException as error:
                self._error = error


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
    first_token_s: float | None
    llm_total_s: float
    tts_s: float
    sentences: int
    first_audio_at: float | None


def speak_stream(llm, tts, play: Callable, messages: list[dict[str, str]]) -> StreamedReply:
    sentences: queue.Queue = queue.Queue()
    stop = threading.Event()
    player = SequentialPlayer(play)
    producer = _ReplyProducer(llm, messages, sentences, stop)
    player.start()
    producer.start()

    tts_s = 0.0
    spoken = 0
    try:
        while True:
            sentence = sentences.get()
            if sentence is _DONE:
                break
            started = time.perf_counter()
            speech = tts.synthesize(sentence)
            tts_s += time.perf_counter() - started
            if speech is not None:
                player.submit(speech.samples, speech.sample_rate)
                spoken += 1
    except BaseException:
        stop.set()
        player.abort()
        raise

    producer.join()
    player.finish()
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
        first_token_s=producer.first_token_s,
        llm_total_s=producer.total_s,
        tts_s=tts_s,
        sentences=spoken,
        first_audio_at=player.first_audio_at,
    )
