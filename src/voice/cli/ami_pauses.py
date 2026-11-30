import argparse
from pathlib import Path

from voice.ami import extract, load_all, meeting_splits, summarize, write_csv
from voice.ami_audio import compute_regions, load_regions, save_regions
from voice.config import VadConfig
from voice.stages.vad import create_vad


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a table of pauses from the AMI audio and annotations")
    parser.add_argument("--annotations", type=Path, default=Path("data/ami/annotations"))
    parser.add_argument("--audio", type=Path, default=Path("data/ami/audio"))
    parser.add_argument("--regions", type=Path, default=Path("data/ami/regions.json"))
    parser.add_argument("--out", type=Path, default=Path("data/ami/pauses.csv"))
    parser.add_argument("--refresh", action="store_true", help="run the voice detector again")
    args = parser.parse_args(argv)

    splits = meeting_splits(args.audio)
    loaded, skipped = load_all(args.annotations, splits)

    if args.regions.exists() and not args.refresh:
        regions = load_regions(args.regions)
    else:
        cfg = VadConfig()
        print(f"running the voice detector on {len(loaded)} meetings, this takes a while")
        regions = compute_regions(args.audio, args.annotations, set(loaded), create_vad(cfg), cfg.threshold)
        save_regions(regions, args.regions)

    result = extract(loaded, skipped, splits, regions)
    write_csv(result.pauses, args.out)
    print(summarize(result, splits))
    print(f"wrote {len(result.pauses)} pauses to {args.out}")


if __name__ == "__main__":
    main()
