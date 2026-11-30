import argparse
import time
from pathlib import Path

from voice.ami_audio import collect_audio
from voice.stages.smart_turn import SmartTurnModel
from voice.turn_eval import (
    compare,
    format_outcomes,
    load_scores,
    read_pauses,
    sample,
    save_scores,
    score_probabilities,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare Smart Turn with a silence wait on AMI pauses")
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--pauses", type=Path, default=Path("data/ami/pauses.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("data/ami/annotations"))
    parser.add_argument("--audio", type=Path, default=Path("data/ami/audio"))
    parser.add_argument("--samples", type=int, default=300, help="pauses per label")
    parser.add_argument("--scores", type=Path, help="where to keep the model scores")
    parser.add_argument("--refresh", action="store_true", help="run the model again")
    args = parser.parse_args(argv)

    scores_path = args.scores or Path(f"data/ami/smart-turn-{args.split}.json")
    if scores_path.exists() and not args.refresh:
        rows = load_scores(scores_path)
    else:
        pauses = sample(read_pauses(args.pauses, args.split), args.samples)
        store = collect_audio(
            args.audio, args.annotations, {p.meeting for p in pauses}, f"{args.split}-*.parquet"
        )
        started = time.time()

        def progress(done: int, total: int) -> None:
            print(f"{done}/{total} pauses scored, {time.time() - started:.0f} s", flush=True)

        rows = score_probabilities(SmartTurnModel(), store, pauses, progress=progress)
        save_scores(rows, scores_path)

    print(f"\n{args.split} split")
    print(format_outcomes(compare(rows)))


if __name__ == "__main__":
    main()
