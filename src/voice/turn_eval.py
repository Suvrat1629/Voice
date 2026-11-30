import csv
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHECKS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
TIMEOUT_S = 2.0
WINDOW_S = 8


@dataclass(frozen=True)
class Pause:
    meeting: str
    speaker: str
    start: float
    gap: float
    label: str
    human_gap: float | None


def read_pauses(path: Path, split: str) -> list[Pause]:
    pauses = []
    for row in csv.DictReader(path.open()):
        if row["split"] != split or row["has_vocalsound"] == "True":
            continue
        mid_thought = row["label"] == "hold" and row["inside_act"] == "True"
        if not (mid_thought or row["label"] == "shift"):
            continue
        resume = row["own_resume_s"]
        onset = row["other_onset_s"]
        pauses.append(
            Pause(
                meeting=row["meeting"],
                speaker=row["speaker"],
                start=float(row["pause_start_s"]),
                gap=float(resume) if resume else float("inf"),
                label="hold" if row["label"] == "hold" else "shift",
                human_gap=float(onset) if onset else None,
            )
        )
    return pauses


def sample(pauses: list[Pause], per_label: int, seed: int = 0) -> list[Pause]:
    rng = random.Random(seed)
    chosen = []
    for label in ("hold", "shift"):
        group = [p for p in pauses if p.label == label]
        chosen += rng.sample(group, min(per_label, len(group)))
    return chosen


def score_probabilities(model, store, pauses: list[Pause], seed: int = 0, progress=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    results = []
    for i, pause in enumerate(pauses):
        speaker = store.get((pause.meeting, pause.speaker))
        if speaker is None:
            continue
        probs = {}
        for d in CHECKS:
            if d > pause.gap:
                break
            probs[d] = model.probability(speaker.window(pause.start + d, WINDOW_S, rng))
        results.append({**pause.__dict__, "probs": {str(k): v for k, v in probs.items()}})
        if progress and (i + 1) % 100 == 0:
            progress(i + 1, len(pauses))
    return results


def save_scores(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, default=lambda x: None if x == float("inf") else x))


def load_scores(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    for row in rows:
        row["gap"] = float("inf") if row["gap"] is None else row["gap"]
    return rows


def smart_turn_decision(row: dict, threshold: float) -> float | None:
    for d in CHECKS:
        p = row["probs"].get(str(d))
        if p is not None and p >= threshold:
            return d
    return TIMEOUT_S if row["gap"] >= TIMEOUT_S else None


def silence_decision(row: dict, wait: float) -> float | None:
    return wait if row["gap"] >= wait else None


@dataclass(frozen=True)
class Outcome:
    method: str
    false_interruptions: float
    missed: float
    median_delay: float
    mean_delay: float
    holds: int
    shifts: int


def summarize(rows: list[dict], decide, method: str) -> Outcome:
    holds = [r for r in rows if r["label"] == "hold"]
    shifts = [r for r in rows if r["label"] == "shift"]
    interrupted = sum(decide(r) is not None for r in holds)
    delays = [d for d in (decide(r) for r in shifts) if d is not None]
    return Outcome(
        method=method,
        false_interruptions=interrupted / len(holds),
        missed=1 - len(delays) / len(shifts),
        median_delay=statistics.median(delays) if delays else float("nan"),
        mean_delay=statistics.fmean(delays) if delays else float("nan"),
        holds=len(holds),
        shifts=len(shifts),
    )


def compare(rows: list[dict], waits=(0.3, 0.5, 0.7, 1.0, 1.5, 2.0), thresholds=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95)):
    outcomes = [summarize(rows, lambda r, w=w: silence_decision(r, w), f"silence {w:g} s") for w in waits]
    outcomes += [
        summarize(rows, lambda r, t=t: smart_turn_decision(r, t), f"smart turn >= {t:g}") for t in thresholds
    ]
    return outcomes


def format_outcomes(outcomes: list[Outcome]) -> str:
    lines = [f"{'method':<20}{'interrupts':>12}{'no reply':>10}{'median wait':>13}{'mean wait':>11}"]
    for o in outcomes:
        lines.append(
            f"{o.method:<20}{o.false_interruptions:>12.0%}{o.missed:>10.0%}"
            f"{o.median_delay:>12.2f}s{o.mean_delay:>10.2f}s"
        )
    lines.append(f"({outcomes[0].holds} mid-thought pauses, {outcomes[0].shifts} real turn ends)")
    return "\n".join(lines)
