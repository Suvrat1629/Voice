import csv
import math
import re
import statistics
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MIN_PAUSE_S = 0.2
LOOKAHEAD_S = 5.0
CONTEXT_WORDS = 12
BACKCHANNEL_TYPE = "ami_da_1"

NITE = "{http://nite.sourceforge.net/}"
SPAN = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")
DA_TYPE = re.compile(r"id\((ami_da_\d+)\)")

CSV_FIELDS = [
    "meeting",
    "split",
    "speaker",
    "pause_start_s",
    "own_resume_s",
    "other_onset_s",
    "next_speaker",
    "label",
    "has_vocalsound",
    "inside_act",
    "last_words",
]


@dataclass(frozen=True)
class Word:
    pos: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Act:
    start: float
    end: float
    backchannel: bool


@dataclass
class Speaker:
    words: list[Word] = field(default_factory=list)
    acts: list[Act] = field(default_factory=list)
    vocals: list[tuple[float, float]] = field(default_factory=list)
    backchannel_words: set[int] = field(default_factory=set)
    act_of: dict[int, int] = field(default_factory=dict)
    covered_words: int = 0
    skipped_words: int = 0

    def __post_init__(self) -> None:
        self._starts: list[float] = []
        self._substantive: list[Act] = []
        self._word_starts: list[float] = []

    def index(self) -> None:
        self.words.sort(key=lambda w: (w.start, w.pos))
        self.acts.sort(key=lambda a: a.start)
        self._starts = [a.start for a in self.acts if not a.backchannel]
        self._substantive = [a for a in self.acts if not a.backchannel]
        self._word_starts = [w.start for w in self.words]

    def word_index_at(self, t: float) -> int | None:
        i = bisect_right(self._word_starts, t) - 1
        return i if i >= 0 else None

    def first_onset_after(self, t: float) -> float | None:
        i = bisect_left(self._starts, t)
        return self._substantive[i].start if i < len(self._substantive) else None

    def distance_to_speech(self, t: float, lookback: float) -> float | None:
        index = bisect_right(self._starts, t) - 1
        nearest = None
        for j in range(index, max(index - 6, -1), -1):
            act = self._substantive[j]
            if act.start < t < act.end:
                return 0.0
            if act.end <= t and t - act.end <= lookback:
                nearest = t - act.end if nearest is None else min(nearest, t - act.end)
        return nearest

    def speaking_at(self, t: float) -> bool:
        i = bisect_right(self._starts, t) - 1
        return any(self._substantive[j].start < t < self._substantive[j].end for j in (i - 1, i) if j >= 0)


@dataclass(frozen=True)
class Pause:
    meeting: str
    split: str
    speaker: str
    pause_start_s: float
    own_resume_s: float | None
    other_onset_s: float | None
    next_speaker: str
    label: str
    has_vocalsound: bool
    inside_act: bool
    last_words: str

    def row(self) -> dict:
        return {
            key: "" if value is None else (round(value, 3) if isinstance(value, float) else value)
            for key, value in self.__dict__.items()
        }


def _time(element: ET.Element, name: str) -> float | None:
    try:
        value = float(element.get(name, ""))
    except ValueError:
        return None
    return None if math.isnan(value) else value


def parse_words(path: Path) -> tuple[Speaker, dict[str, int]]:
    speaker = Speaker()
    positions: dict[str, int] = {}
    for pos, element in enumerate(ET.parse(path).getroot()):
        positions[element.get(f"{NITE}id", "")] = pos
        start, end = _time(element, "starttime"), _time(element, "endtime")
        if element.tag == "w" and element.get("punc") != "true":
            if start is None or end is None:
                speaker.skipped_words += 1
            else:
                speaker.words.append(Word(pos, start, end, (element.text or "").strip()))
        elif element.tag == "vocalsound" and start is not None and end is not None:
            speaker.vocals.append((start, end))
    return speaker, positions


def parse_acts(path: Path, positions: dict[str, int], speaker: Speaker) -> None:
    by_pos = sorted(speaker.words, key=lambda w: w.pos)
    word_positions = [w.pos for w in by_pos]
    for dact in ET.parse(path).getroot():
        kind = next(
            (m.group(1) for p in dact.findall(f"{NITE}pointer") if (m := DA_TYPE.search(p.get("href", "")))),
            None,
        )
        backchannel = kind == BACKCHANNEL_TYPE
        for child in dact.findall(f"{NITE}child"):
            span = SPAN.search(child.get("href", ""))
            if not span:
                continue
            first = positions.get(span.group(1))
            last = positions.get(span.group(2) or span.group(1))
            if first is None or last is None:
                continue
            lo, hi = bisect_left(word_positions, first), bisect_right(word_positions, last)
            covered = by_pos[lo:hi]
            if not covered:
                continue
            speaker.covered_words += len(covered)
            speaker.act_of.update({w.pos: len(speaker.acts) for w in covered})
            speaker.acts.append(Act(covered[0].start, max(w.end for w in covered), backchannel))
            if backchannel:
                speaker.backchannel_words.update(w.pos for w in covered)


def load_meeting(annotations: Path, meeting: str) -> dict[str, Speaker]:
    speakers: dict[str, Speaker] = {}
    for words_file in sorted((annotations / "words").glob(f"{meeting}.*.words.xml")):
        letter = words_file.name.split(".")[1]
        acts_file = annotations / "dialogueActs" / f"{meeting}.{letter}.dialog-act.xml"
        if not acts_file.exists():
            raise FileNotFoundError(f"{meeting}: no dialogue acts for speaker {letter}")
        speaker, positions = parse_words(words_file)
        parse_acts(acts_file, positions, speaker)
        speaker.index()
        speakers[letter] = speaker
    if not speakers:
        raise FileNotFoundError(f"{meeting}: no word files")
    return speakers


def find_pauses(
    meeting: str,
    split: str,
    speakers: dict[str, Speaker],
    regions: dict[str, list[tuple[float, float]]],
) -> list[Pause]:
    pauses = []
    for letter, speaker in speakers.items():
        spans = regions.get(letter, [])
        words = speaker.words
        others = {k: v for k, v in speakers.items() if k != letter}
        for i, (_, t0) in enumerate(spans):
            following = spans[i + 1][0] if i + 1 < len(spans) else None
            gap = following - t0 if following is not None else math.inf
            k = speaker.word_index_at(t0)
            if gap < MIN_PAUSE_S or k is None or words[k].pos in speaker.backchannel_words:
                continue
            word = words[k]
            next_word = words[k + 1] if k + 1 < len(words) else None
            resume = gap if gap <= LOOKAHEAD_S else None

            onsets = {}
            for other_letter, other in others.items():
                onset = other.first_onset_after(t0)
                if onset is not None and onset - t0 <= LOOKAHEAD_S:
                    onsets[other_letter] = onset - t0
            next_speaker, other_onset = min(onsets.items(), key=lambda kv: kv[1], default=("", None))

            if any(other.speaking_at(t0) for other in others.values()):
                label = "overlap"
            elif resume is not None and (other_onset is None or resume <= other_onset):
                label, next_speaker = "hold", letter
            elif other_onset is not None:
                label = "shift"
            else:
                label = "none"

            window_end = t0 + min(gap, LOOKAHEAD_S)
            pauses.append(
                Pause(
                    meeting=meeting,
                    split=split,
                    speaker=letter,
                    pause_start_s=t0,
                    own_resume_s=resume,
                    other_onset_s=other_onset,
                    next_speaker=next_speaker,
                    label=label,
                    has_vocalsound=any(s < window_end and e > t0 for s, e in speaker.vocals),
                    inside_act=next_word is not None
                    and word.pos in speaker.act_of
                    and speaker.act_of[word.pos] == speaker.act_of.get(next_word.pos),
                    last_words=" ".join(w.text for w in words[max(0, k - CONTEXT_WORDS + 1) : k + 1]),
                )
            )
    return pauses


def meeting_splits(audio_dir: Path) -> dict[str, str]:
    import pyarrow.parquet as pq

    splits: dict[str, str] = {}
    for path in sorted(audio_dir.glob("*.parquet")):
        split = path.name.split("-")[0]
        for meeting in set(pq.read_table(path, columns=["meeting_id"]).column("meeting_id").to_pylist()):
            if splits.setdefault(meeting, split) != split:
                raise ValueError(f"{meeting} appears in both {splits[meeting]} and {split}")
    return splits


@dataclass
class Extraction:
    pauses: list[Pause] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    words: int = 0
    covered_words: int = 0
    skipped_words: int = 0


def load_all(
    annotations: Path, splits: dict[str, str]
) -> tuple[dict[str, dict[str, Speaker]], dict[str, str]]:
    loaded: dict[str, dict[str, Speaker]] = {}
    skipped: dict[str, str] = {}
    for meeting in sorted(splits):
        try:
            loaded[meeting] = load_meeting(annotations, meeting)
        except FileNotFoundError as error:
            skipped[meeting] = str(error)
    return loaded, skipped


def extract(
    loaded: dict[str, dict[str, Speaker]],
    skipped: dict[str, str],
    splits: dict[str, str],
    regions: dict[str, dict[str, list[tuple[float, float]]]],
) -> Extraction:
    result = Extraction(skipped=skipped)
    for meeting, speakers in loaded.items():
        result.pauses.extend(find_pauses(meeting, splits[meeting], speakers, regions.get(meeting, {})))
        for speaker in speakers.values():
            result.words += len(speaker.words)
            result.covered_words += speaker.covered_words
            result.skipped_words += speaker.skipped_words
    return result


def write_csv(pauses: list[Pause], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(p.row() for p in pauses)


def summarize(result: Extraction, splits: dict[str, str]) -> str:
    kept = {m for m in splits if m not in result.skipped}
    lines = []
    for split in sorted(set(splits.values())):
        meetings = {m for m in kept if splits[m] == split}
        counts = Counter(p.label for p in result.pauses if p.split == split)
        lines.append(f"{split}: {len(meetings)} meetings, {sum(counts.values())} pauses {dict(sorted(counts.items()))}")
    for label in ("hold", "shift"):
        gaps = [
            (p.own_resume_s if label == "hold" else p.other_onset_s)
            for p in result.pauses
            if p.label == label
        ]
        if gaps:
            lines.append(f"median {label} gap: {statistics.median(gaps):.2f} s over {len(gaps)} pauses")
    holds = [p for p in result.pauses if p.label == "hold"]
    inside = sum(p.inside_act for p in holds)
    lines.append(f"holds inside one dialogue act: {inside}, between two acts: {len(holds) - inside}")
    bands = [(0.2, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 2.0), (2.0, 5.1)]
    resumed = [p.own_resume_s for p in result.pauses if p.own_resume_s is not None]
    shares = ", ".join(f"{lo}-{hi:g} s: {sum(lo <= g < hi for g in resumed)}" for lo, hi in bands)
    lines.append(f"pauses by length: {shares}")
    lines.append(f"pauses containing a laugh/cough: {sum(p.has_vocalsound for p in result.pauses)}")
    if result.words:
        lines.append(
            f"words not covered by any dialogue act: {1 - result.covered_words / result.words:.1%}; "
            f"words skipped for missing times: {result.skipped_words}"
        )
    for meeting, reason in result.skipped.items():
        lines.append(f"skipped {meeting}: {reason}")
    return "\n".join(lines)
