import json
import struct
from bisect import bisect_left
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MIN_SPEECH_CHUNKS = 3
TARGET_PEAK = 0.3
MAX_GAIN = 20.0

Regions = dict[str, dict[str, list[tuple[float, float]]]]


def speaker_letters(annotations: Path) -> dict[tuple[str, str], str]:
    root = ET.parse(annotations / "corpusResources" / "meetings.xml").getroot()
    return {
        (meeting.get("observation"), speaker.get("global_name")): speaker.get("nxt_agent")
        for meeting in root
        for speaker in meeting
    }


def decode_wav(data: bytes) -> np.ndarray:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    fmt = None
    pos = 12
    while pos + 8 <= len(data):
        name, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if name == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif name == b"data" and fmt is not None:
            tag, channels, rate, _, _, bits = fmt
            if rate != SAMPLE_RATE or channels != 1:
                raise ValueError("AMI clips are expected to be 16 kHz mono")
            if tag == 1 and bits == 16:
                return np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype("float32") / 32768
            if tag == 3 and bits == 32:
                return np.frombuffer(body[: len(body) // 4 * 4], dtype="<f4").astype("float32")
            raise ValueError(f"unsupported WAV format {tag} with {bits} bits")
        pos += 8 + size + (size & 1)
    raise ValueError("WAV file has no data")


def read_clips(path: Path, meetings: set[str]) -> Iterator[tuple[str, str, float, np.ndarray]]:
    import pyarrow.parquet as pq

    columns = ["meeting_id", "speaker_id", "begin_time", "audio"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            if row["meeting_id"] in meetings:
                yield row["meeting_id"], row["speaker_id"], row["begin_time"], decode_wav(row["audio"]["bytes"])


def raise_level(samples: np.ndarray) -> np.ndarray:
    peak = float(np.abs(samples).max()) if len(samples) else 0.0
    if peak <= 0:
        return samples
    return samples * min(TARGET_PEAK / peak, MAX_GAIN)


def speech_regions(samples: np.ndarray, vad, threshold: float, offset: float) -> list[tuple[float, float]]:
    size = vad.chunk_samples
    vad.reset()
    regions = []
    run_start = None
    count = len(samples) // size
    for i in range(count + 1):
        speaking = i < count and vad.probability(samples[i * size : (i + 1) * size]) >= threshold
        if speaking and run_start is None:
            run_start = i
        elif not speaking and run_start is not None:
            if i - run_start >= MIN_SPEECH_CHUNKS:
                regions.append((offset + run_start * size / SAMPLE_RATE, offset + i * size / SAMPLE_RATE))
            run_start = None
    return regions


def merge(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(regions):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def compute_regions(
    audio_dir: Path, annotations: Path, meetings: set[str], vad, threshold: float
) -> Regions:
    letters = speaker_letters(annotations)
    collected: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for path in sorted(audio_dir.glob("*.parquet")):
        for meeting, speaker_id, begin, samples in read_clips(path, meetings):
            letter = letters[(meeting, speaker_id)]
            found = speech_regions(raise_level(samples), vad, threshold, begin)
            collected.setdefault(meeting, {}).setdefault(letter, []).extend(found)
    return {m: {l: merge(r) for l, r in by_letter.items()} for m, by_letter in collected.items()}


def save_regions(regions: Regions, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(regions))


def load_regions(path: Path) -> Regions:
    raw = json.loads(path.read_text())
    return {m: {l: [tuple(r) for r in rs] for l, rs in by.items()} for m, by in raw.items()}


NOISE_FRAME = 320


@dataclass
class SpeakerAudio:
    begins: list[float] = field(default_factory=list)
    clips: list[np.ndarray] = field(default_factory=list)
    noise: float = 1e-4
    longest: float = 0.0

    def add(self, begin: float, samples: np.ndarray) -> None:
        self.begins.append(begin)
        self.clips.append(np.round(samples * 32767).astype("int16"))

    def finish(self) -> None:
        order = sorted(range(len(self.begins)), key=self.begins.__getitem__)
        self.begins = [self.begins[i] for i in order]
        self.clips = [self.clips[i] for i in order]
        self.longest = max((len(c) for c in self.clips), default=0) / SAMPLE_RATE
        frames = []
        for clip in self.clips[:300]:
            usable = len(clip) // NOISE_FRAME * NOISE_FRAME
            if usable:
                shaped = clip[:usable].astype("float32").reshape(-1, NOISE_FRAME) / 32767
                frames.append(np.sqrt((shaped**2).mean(axis=1)))
        if frames:
            self.noise = max(float(np.percentile(np.concatenate(frames), 5)), 1e-5)

    def window(self, end: float, seconds: float, rng: np.random.Generator) -> np.ndarray:
        size = int(seconds * SAMPLE_RATE)
        start = end - seconds
        out = rng.normal(0, self.noise, size).astype("float32")
        first = bisect_left(self.begins, start - self.longest)
        for begin, clip in zip(self.begins[first:], self.clips[first:]):
            if begin >= end:
                break
            lo = max(int(round((begin - start) * SAMPLE_RATE)), 0)
            skip = max(int(round((start - begin) * SAMPLE_RATE)), 0)
            piece = clip[skip : skip + (size - lo)]
            if len(piece) > 0:
                out[lo : lo + len(piece)] = piece.astype("float32") / 32767
        return out


def collect_audio(
    audio_dir: Path, annotations: Path, meetings: set[str], pattern: str
) -> dict[tuple[str, str], SpeakerAudio]:
    letters = speaker_letters(annotations)
    store: dict[tuple[str, str], SpeakerAudio] = {}
    for path in sorted(audio_dir.glob(pattern)):
        for meeting, speaker_id, begin, samples in read_clips(path, meetings):
            store.setdefault((meeting, letters[(meeting, speaker_id)]), SpeakerAudio()).add(begin, samples)
    for speaker in store.values():
        speaker.finish()
    return store
