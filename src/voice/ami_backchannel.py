import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from voice.ami import Speaker
from voice.config import BackchannelConfig
from voice.stages.backchannel import PauseEnergyRule

SAMPLE_RATE = 16000
CHUNK = 512
CHUNK_MS = 1000 * CHUNK / SAMPLE_RATE
PRE_ROLL_S = 0.192
END_SILENCE_S = 0.7
TALKER_LOOKBACK_S = 2.0
TOLERANCES_S = (0.5, 0.2)

Regions = list[tuple[float, float]]


@dataclass(frozen=True)
class Real:
    meeting: str
    listener: str
    talker: str | None
    start: float


@dataclass(frozen=True)
class Cue:
    time: float
    trailing: bool


def real_backchannels(meeting: str, speakers: dict[str, Speaker]) -> list[Real]:
    found = []
    for listener, speaker in speakers.items():
        for act in (a for a in speaker.acts if a.backchannel):
            best = None
            for letter, other in speakers.items():
                if letter == listener:
                    continue
                candidate = other.distance_to_speech(act.start, TALKER_LOOKBACK_S)
                if candidate is not None and (best is None or candidate < best[0]):
                    best = (candidate, letter)
            found.append(Real(meeting, listener, best[1] if best else None, act.start))
    return sorted(found, key=lambda r: r.start)


def where_it_falls(real: Real, talker_regions: Regions) -> tuple[str, float | None, float | None]:
    starts = [r[0] for r in talker_regions]
    i = bisect_right(starts, real.start) - 1
    if i < 0:
        return "other", None, None
    start, end = talker_regions[i]
    if real.start <= end:
        return "during speech", None, None
    since = real.start - end
    if since > TALKER_LOOKBACK_S:
        return "other", None, None
    following = talker_regions[i + 1][0] if i + 1 < len(talker_regions) else None
    length = following - end if following is not None else None
    return "in a pause", since, length


def describe(reals: list[Real], regions: dict[tuple[str, str], Regions], minutes: float) -> list[str]:
    with_talker = [r for r in reals if r.talker is not None]
    places: dict[str, list] = {"during speech": [], "in a pause": [], "other": []}
    for real in with_talker:
        place, since, length = where_it_falls(real, regions.get((real.meeting, real.talker), []))
        places[place].append((since, length))
    total = len(with_talker)
    lines = [
        f"{len(reals)} listener backchannels in {minutes:.0f} speaker-minutes "
        f"({len(reals) / minutes:.2f} per minute); {total} have a talker within {TALKER_LOOKBACK_S:g} s"
    ]
    for place, items in places.items():
        lines.append(f"  {place}: {len(items)} ({len(items) / total:.0%})")
    pauses = places["in a pause"]
    if pauses:
        since = [s for s, _ in pauses]
        lengths = [l for _, l in pauses if l is not None]
        spread = ""
        if len(since) >= 2:
            q = statistics.quantiles(since, n=4)
            spread = f" (middle half {q[0]:.2f}-{q[2]:.2f} s)"
        lines.append(
            f"  inside a pause, they start {statistics.median(since):.2f} s after it begins{spread}"
            + (f"; those pauses last {statistics.median(lengths):.2f} s (median)" if lengths else "")
        )
    return lines


def build_timeline(speaker_audio, seconds: float, rng: np.random.Generator) -> np.ndarray:
    return speaker_audio.window(seconds, seconds, rng)


def simulate_cues(timeline: np.ndarray, regions: Regions, cfg: BackchannelConfig) -> list[Cue]:
    now = [0.0]
    rule = PauseEnergyRule(cfg, SAMPLE_RATE, clock=lambda: now[0])
    utterances: list[Regions] = []
    for region in regions:
        if utterances and region[0] - utterances[-1][-1][1] < END_SILENCE_S:
            utterances[-1].append(region)
        else:
            utterances.append([region])

    cues = []
    for utterance in utterances:
        first = int(max(utterance[0][0] - PRE_ROLL_S, 0) * SAMPLE_RATE)
        for i, (_, end) in enumerate(utterance):
            trailing = i == len(utterance) - 1
            gap = END_SILENCE_S if trailing else utterance[i + 1][0] - end
            end_sample = int(end * SAMPLE_RATE)
            rule.reset()
            for k in range(max(1, int(cfg.min_pause_ms // CHUNK_MS)), int(gap * 1000 // CHUNK_MS) + 1):
                silence_ms = k * CHUNK_MS
                if silence_ms > cfg.max_pause_ms:
                    break
                now[0] = end + silence_ms / 1000
                if rule.should_backchannel(timeline[first : end_sample + k * CHUNK], silence_ms):
                    cues.append(Cue(now[0], trailing))
                    break
    return cues


@dataclass(frozen=True)
class Score:
    cues: int
    real: int
    precision: dict[float, float]
    recall: dict[float, float]
    false_per_minute: dict[float, float]
    cues_per_minute: float
    trailing_share: float

    def f1(self, tolerance: float = 0.5) -> float:
        p, r = self.precision[tolerance], self.recall[tolerance]
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _near(times: list[float], t: float, tolerance: float) -> bool:
    i = bisect_left(times, t - tolerance)
    return i < len(times) and times[i] <= t + tolerance


def score(cues_by_talker: dict, real_by_talker: dict, minutes: float) -> Score:
    all_cues = [c for key in cues_by_talker for c in cues_by_talker[key]]
    precision, recall, false_rate = {}, {}, {}
    total_real = sum(len(v) for v in real_by_talker.values())
    for tol in TOLERANCES_S:
        hit_cues = sum(
            _near(sorted(real_by_talker.get(key, [])), c.time, tol)
            for key, cues in cues_by_talker.items()
            for c in cues
        )
        hit_real = sum(
            _near(sorted(c.time for c in cues_by_talker.get(key, [])), t, tol)
            for key, times in real_by_talker.items()
            for t in times
        )
        precision[tol] = hit_cues / len(all_cues) if all_cues else 0.0
        recall[tol] = hit_real / total_real if total_real else 0.0
        false_rate[tol] = (len(all_cues) - hit_cues) / minutes
    return Score(
        cues=len(all_cues),
        real=total_real,
        precision=precision,
        recall=recall,
        false_per_minute=false_rate,
        cues_per_minute=len(all_cues) / minutes,
        trailing_share=sum(c.trailing for c in all_cues) / len(all_cues) if all_cues else 0.0,
    )


def random_cues(cues_by_talker: dict, regions_by_talker: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for key, cues in cues_by_talker.items():
        regions = regions_by_talker.get(key)
        if not regions:
            out[key] = []
            continue
        low, high = regions[0][0], regions[-1][1]
        out[key] = [Cue(float(t), False) for t in sorted(rng.uniform(low, high, len(cues)))]
    return out


def format_score(name: str, s: Score) -> str:
    return (
        f"{name:<34}{s.cues_per_minute:>7.2f}/min"
        f"{s.precision[0.5]:>9.0%}{s.recall[0.5]:>8.0%}{s.false_per_minute[0.5]:>9.2f}"
        f"{s.precision[0.2]:>9.0%}{s.recall[0.2]:>8.0%}{s.trailing_share:>9.0%}"
    )


HEADER = (
    f"{'':<34}{'cues':>11}{'prec 500':>9}{'rec 500':>8}{'false/min':>9}"
    f"{'prec 200':>9}{'rec 200':>8}{'at turn end':>11}"
)
