import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from voice import benchmarks
from voice.audio.wavio import read_wav
from voice.config import load_config
from voice.errors import ConfigError
from voice.interruptions import is_reaction, make_interruption_check
from voice.log import setup_logging
from voice.pipeline import build_pipeline

logger = logging.getLogger(__name__)


def find_wavs(directory: str, limit: int | None) -> list[Path]:
    wavs = sorted(Path(directory).glob("*.wav"))
    return wavs[:limit] if limit else wavs


def save_json(path: str, data: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(f"Saved {out}")


def command_latency(args, cfg, pipeline) -> int:
    wavs = find_wavs(args.clips, args.limit)
    if not wavs:
        raise SystemExit(f"No WAV files in {args.clips}")
    print(f"Running {len(wavs)} clips x {args.repeats} runs through the full pipeline\n")
    rows = benchmarks.run_latency(pipeline, cfg, wavs, args.repeats, args.realtime)
    summary = benchmarks.summarize_latency(rows)
    print(benchmarks.format_latency(summary))

    if args.out:
        save_json(
            args.out,
            {
                "clips": args.clips,
                "repeats": args.repeats,
                "realtime": args.realtime,
                "speculate_after_ms": cfg.turn.speculate_after_ms,
                "rows": rows,
                "summary": summary,
            },
        )

    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())["summary"]
        problems = benchmarks.compare_to_baseline(summary, baseline, args.tolerance)
        if problems:
            print("\nSlower than the baseline:")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print(f"\nWithin {args.tolerance:.0%} of the baseline")
    return 0


def command_barge_in(args, cfg, pipeline) -> int:
    check = make_interruption_check(pipeline.stt, cfg.audio.sample_rate)
    wavs = find_wavs(args.clips, args.limit)
    if not wavs:
        raise SystemExit(f"No WAV files in {args.clips}")
    print(f"Replaying {len(wavs)} clips into a simulated talking bot at real-time speed\n")
    rows = []
    for wav in wavs:
        samples, rate = read_wav(wav)
        text = pipeline.stt.transcribe(samples, rate).text
        expected = "reaction" if is_reaction(text) else "interruption"
        result = benchmarks.measure_barge_in(
            pipeline.vad, check, cfg.vad, cfg.turn, samples, rate
        )
        row = {"wav": wav.name, "text": text, "expected": expected, **result}
        rows.append(row)
        silent = row.get("silent_after_s")
        stopped = row.get("stopped_after_s")
        print(
            f"{wav.name:32} {expected:12} -> {'interrupted' if row.get('interrupted') else 'ignored':11} "
            f"silent after {'n/a' if silent is None else f'{silent * 1000:.0f} ms':>7}  "
            f"cancelled after {'n/a' if stopped is None else f'{stopped * 1000:.0f} ms':>7}  {text!r}"
        )
    summary = benchmarks.barge_in_rows_to_summary(rows)
    print(f"\n{json.dumps(summary, indent=2)}")
    if args.out:
        save_json(args.out, {"clips": args.clips, "rows": rows, "summary": summary})
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark latency and barge-in on recorded clips.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    latency = sub.add_parser("latency", help="Time the full pipeline on recorded utterances")
    latency.add_argument("--clips", default="recordings/chat")
    latency.add_argument("--repeats", type=int, default=3)
    latency.add_argument("--limit", type=int, default=None, help="Use only the first N clips")
    latency.add_argument("--out", default=None, help="Write rows and summary to this JSON file")
    latency.add_argument("--baseline", default=None, help="Fail if slower than this saved JSON")
    latency.add_argument("--tolerance", type=float, default=0.2)
    latency.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Play the clips at real-time speed so the silence wait really elapses",
    )
    latency.add_argument(
        "--speculate-ms", type=int, default=None, help="Override speculate_after_ms (0 turns it off)"
    )
    latency.set_defaults(handler=command_latency)

    barge = sub.add_parser("barge-in", help="Measure how fast the bot goes quiet when interrupted")
    barge.add_argument("--clips", default="recordings/chat")
    barge.add_argument("--limit", type=int, default=None)
    barge.add_argument("--out", default=None)
    barge.set_defaults(handler=command_barge_in)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    override = getattr(args, "speculate_ms", None)
    if override is not None:
        cfg = dataclasses.replace(cfg, turn=dataclasses.replace(cfg.turn, speculate_after_ms=override))
    setup_logging(cfg.logging)
    try:
        pipeline = build_pipeline(cfg)
        pipeline.load()
    except ConfigError as error:
        raise SystemExit(str(error))
    sys.exit(args.handler(args, cfg, pipeline))


if __name__ == "__main__":
    main()
