import argparse
import dataclasses
import itertools
from pathlib import Path

import numpy as np

from voice.ami import load_all, meeting_splits
from voice.ami_audio import collect_audio, load_regions
from voice.ami_backchannel import (
    HEADER,
    build_timeline,
    describe,
    format_score,
    random_cues,
    real_backchannels,
    score,
    simulate_cues,
)
from voice.config import BackchannelConfig, load_config

GRID = {
    "window": [(200, 500), (300, 600), (400, 800), (300, 1000)],
    "min_speech_ms": [0, 1500, 2500, 4000],
    "min_gap_s": [4.0, 8.0, 12.0],
    "falling_ratio": [0.0, 0.5, 0.7],
}


def grid_configs(base: BackchannelConfig) -> list[BackchannelConfig]:
    return [
        dataclasses.replace(
            base, min_pause_ms=lo, max_pause_ms=hi, min_speech_ms=speech, min_gap_s=gap, falling_ratio=fall
        )
        for (lo, hi), speech, gap, fall in itertools.product(
            GRID["window"], GRID["min_speech_ms"], GRID["min_gap_s"], GRID["falling_ratio"]
        )
    ]


def describe_config(cfg: BackchannelConfig) -> str:
    return (
        f"pause {cfg.min_pause_ms}-{cfg.max_pause_ms} ms, speech >= {cfg.min_speech_ms} ms, "
        f"gap >= {cfg.min_gap_s:g} s, falling {cfg.falling_ratio:g}"
    )


def run_split(split, splits, loaded, regions, args, configs):
    meetings = sorted(m for m in loaded if splits[m] == split)
    store = collect_audio(args.audio, args.annotations, set(meetings), f"{split}-*.parquet")
    cues = {i: {} for i in range(len(configs))}
    real: dict = {}
    regions_by_talker: dict = {}
    reals_all = []
    minutes = 0.0
    rng = np.random.default_rng(0)
    for meeting in meetings:
        reals = real_backchannels(meeting, loaded[meeting])
        reals_all += reals
        for r in reals:
            if r.talker is not None:
                real.setdefault((meeting, r.talker), []).append(r.start)
        for letter in loaded[meeting]:
            spans = regions.get(meeting, {}).get(letter)
            speaker_audio = store.get((meeting, letter))
            if not spans or speaker_audio is None:
                continue
            regions_by_talker[(meeting, letter)] = spans
            length = spans[-1][1] + 1.0
            minutes += (spans[-1][1] - spans[0][0]) / 60
            timeline = build_timeline(speaker_audio, length, rng)
            for i, cfg in enumerate(configs):
                cues[i][(meeting, letter)] = simulate_cues(timeline, spans, cfg)
        print(f"  {split}: {meeting} done", flush=True)
    return cues, real, regions_by_talker, reals_all, minutes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the backchannel rule with real listeners in AMI")
    parser.add_argument("--annotations", type=Path, default=Path("data/ami/annotations"))
    parser.add_argument("--audio", type=Path, default=Path("data/ami/audio"))
    parser.add_argument("--regions", type=Path, default=Path("data/ami/regions.json"))
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    base = load_config(args.config).backchannel
    splits = meeting_splits(args.audio)
    loaded, _ = load_all(args.annotations, splits)
    regions = load_regions(args.regions)
    configs = [base] + grid_configs(base)

    out: dict = {}
    for split in ("validation", "test"):
        print(f"{split}: simulating {len(configs)} rule settings", flush=True)
        out[split] = run_split(split, splits, loaded, regions, args, configs)

    cues, real, regions_by_talker, reals_all, minutes = out["validation"]
    scores = [score(cues[i], real, minutes) for i in range(len(configs))]
    best = max(range(1, len(configs)), key=lambda i: scores[i].f1(0.5))

    lines = []
    for split in ("validation", "test"):
        _, _, regs, reals_split, mins = out[split]
        lines.append(f"\n{split}")
        lines += describe(reals_split, regs, mins)

    lines.append("\nHow closely the rule's cues match real listeners (cues counted near a real one: +-500 ms, +-200 ms)")
    for split in ("validation", "test"):
        cues_s, real_s, regs, _, mins = out[split]
        lines.append(f"\n{split} ({mins:.0f} speaker-minutes)")
        lines.append(HEADER)
        for name, i in (("current setting", 0), ("tuned on validation", best)):
            lines.append(format_score(name, score(cues_s[i], real_s, mins)))
        lines.append(format_score("random times, same count", score(random_cues(cues_s[best], regs), real_s, mins)))
    lines.append(f"\ncurrent: {describe_config(configs[0])}")
    lines.append(f"tuned:   {describe_config(configs[best])}")
    print("\n".join(lines))
    Path("results").mkdir(exist_ok=True)
    Path("results/phase4b-backchannel.md").write_text("```\n" + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    main()
