import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from voice.agent import TurnResult, VoiceAgent
from voice.audio.listener import utterances_from_chunks, wav_chunks
from voice.audio.session import Listener
from voice.audio.wavio import read_wav
from voice.config import Config

TAIL_SILENCE_S = 1.0
LATENCY_KEYS = (
    "stt_s",
    "llm_first_token_s",
    "tts_s",
    "first_audio_s",
    "total_response_s",
)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "min": min(values),
        "max": max(values),
    }


def latency_row(wav: str, run: int, result: TurnResult) -> dict:
    first_audio = result.first_audio_s
    total = None if first_audio is None else result.turn_wait_ms / 1000 + first_audio
    return {
        "wav": wav,
        "run": run,
        "user_text": result.user_text,
        "turn_wait_s": result.turn_wait_ms / 1000,
        "stt_s": result.stt_s,
        "llm_first_token_s": result.llm_first_token_s,
        "tts_s": result.tts_s,
        "first_audio_s": first_audio,
        "total_response_s": total,
        "sentences": result.sentences,
    }


def paced(chunks, chunk_s: float, clock=time.perf_counter, sleep=time.sleep):
    start = clock()
    for index, chunk in enumerate(chunks):
        wait = start + index * chunk_s - clock()
        if wait > 0:
            sleep(wait)
        yield chunk


def run_latency(
    pipeline, cfg: Config, wavs: list[Path], repeats: int, realtime: bool = True
) -> list[dict]:
    rows = []
    for wav in wavs:
        samples, rate = read_wav(wav)
        for run in range(1, repeats + 1):
            pipeline.vad.reset()
            chunks = wav_chunks(samples, pipeline.vad.chunk_samples, rate, TAIL_SILENCE_S)
            if realtime:
                chunks = paced(chunks, pipeline.vad.chunk_samples / rate)
            speculative = pipeline.speculative_stt()
            listen = utterances_from_chunks(
                chunks,
                pipeline.vad,
                pipeline.make_segmenter(),
                speculative.on_pause if speculative else None,
            )
            results: list[TurnResult] = []
            agent = VoiceAgent(
                listen,
                speculative or pipeline.stt,
                pipeline.llm,
                pipeline.tts,
                lambda s, r: None,
                rate,
            )
            agent.run(on_turn=results.append)
            rows.extend(latency_row(wav.name, run, result) for result in results)
    return rows


def summarize_latency(rows: list[dict]) -> dict:
    summary = {}
    for key in LATENCY_KEYS:
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            summary[key] = stats(values)
    return summary


def compare_to_baseline(summary: dict, baseline: dict, tolerance: float) -> list[str]:
    problems = []
    for key in LATENCY_KEYS:
        if key not in summary or key not in baseline:
            continue
        now = summary[key]["median"]
        before = baseline[key]["median"]
        if now > before * (1 + tolerance):
            problems.append(
                f"{key}: median {now:.2f} s is more than {tolerance:.0%} above the baseline {before:.2f} s"
            )
    return problems


def format_latency(summary: dict) -> str:
    lines = [f"{'metric':20} {'n':>4} {'median':>8} {'p90':>8} {'min':>8} {'max':>8}"]
    for key, value in summary.items():
        lines.append(
            f"{key:20} {value['n']:>4} {value['median']:>7.2f}s {value['p90']:>7.2f}s "
            f"{value['min']:>7.2f}s {value['max']:>7.2f}s"
        )
    return "\n".join(lines)


class PacedSource:
    def __init__(self, chunks: list[np.ndarray], chunk_s: float, clock=time.perf_counter) -> None:
        self._chunks = chunks
        self._chunk_s = chunk_s
        self._clock = clock
        self._index = 0
        self.started_at: float | None = None

    def start(self) -> float:
        self.started_at = self._clock()
        return self.started_at

    def get(self, timeout: float | None = None) -> np.ndarray | None:
        if self.started_at is None:
            self.start()
        if self._index >= len(self._chunks):
            time.sleep(timeout or 0)
            return None
        wait = self.started_at + self._index * self._chunk_s - self._clock()
        if wait > 0:
            if timeout is not None and wait > timeout:
                time.sleep(timeout)
                return None
            time.sleep(wait)
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


class RecordingSpeaker:
    def __init__(self, clock=time.perf_counter) -> None:
        self._clock = clock
        self.events: list[tuple[float, str]] = []

    def hold(self, on: bool) -> None:
        self.events.append((self._clock(), "hold" if on else "release"))

    def first(self, name: str) -> float | None:
        return next((t for t, event in self.events if event == name), None)


def speech_onset_s(vad, samples: np.ndarray, sample_rate: int, threshold: float) -> float | None:
    vad.reset()
    chunk_s = vad.chunk_samples / sample_rate
    for index, chunk in enumerate(wav_chunks(samples, vad.chunk_samples, sample_rate, 0.0)):
        if vad.probability(chunk) >= threshold:
            return index * chunk_s
    return None


def measure_barge_in(
    vad,
    check: Callable[[np.ndarray], bool],
    vad_cfg,
    turn_cfg,
    samples: np.ndarray,
    sample_rate: int,
    lead_s: float = 1.0,
    tail_s: float = 2.5,
    chunk_s: float | None = None,
) -> dict:
    onset = speech_onset_s(vad, samples, sample_rate, vad_cfg.threshold)
    if onset is None:
        return {"skipped": "no speech found"}
    mono = np.asarray(samples, dtype="float32").reshape(len(samples), -1)[:, 0]
    padded = np.concatenate(
        [np.zeros(int(lead_s * sample_rate), dtype="float32"), mono,
         np.zeros(int(tail_s * sample_rate), dtype="float32")]
    )
    chunks = list(wav_chunks(padded, vad.chunk_samples, sample_rate, 0.0))
    real_chunk_s = vad.chunk_samples / sample_rate
    source = PacedSource(chunks, chunk_s if chunk_s is not None else real_chunk_s)
    speaker = RecordingSpeaker()
    listener = Listener(
        source, vad, lambda: None, vad_cfg, turn_cfg, sample_rate,
        is_interruption=check, hold=speaker.hold,
    )
    done = threading.Event()
    duration = len(chunks) * (chunk_s if chunk_s is not None else real_chunk_s)
    threading.Timer(duration + 0.5, done.set).start()

    started = source.start()
    interrupted = listener.watch_for_interruption(done)
    ended = time.perf_counter()
    done.set()

    onset_at = started + (lead_s + onset) * (
        (chunk_s / real_chunk_s) if chunk_s is not None else 1.0
    )
    held_at = speaker.first("hold")
    return {
        "interrupted": interrupted,
        "held": held_at is not None,
        "released": speaker.first("release") is not None,
        "silent_after_s": None if held_at is None else held_at - onset_at,
        "stopped_after_s": (ended - onset_at) if interrupted else None,
    }


def barge_in_rows_to_summary(rows: list[dict]) -> dict:
    summary = {}
    for label in ("interruption", "reaction"):
        group = [row for row in rows if row.get("expected") == label and "skipped" not in row]
        summary[label] = {
            "clips": len(group),
            "correct": sum(1 for row in group if row["interrupted"] == (label == "interruption")),
        }
        silent = [row["silent_after_s"] for row in group if row.get("silent_after_s") is not None]
        stopped = [row["stopped_after_s"] for row in group if row.get("stopped_after_s") is not None]
        if silent:
            summary[label]["silent_after_s"] = stats(silent)
        if stopped:
            summary[label]["stopped_after_s"] = stats(stopped)
    return summary

