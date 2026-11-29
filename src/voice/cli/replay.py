import argparse
import dataclasses
import functools
import json
import logging
import statistics
from pathlib import Path

from voice.agent import TurnResult, VoiceAgent
from voice.audio.devices import play
from voice.config import load_config
from voice.errors import ConfigError
from voice.audio.listener import utterances_from_chunks, wav_chunks
from voice.log import setup_logging
from voice.pipeline import build_pipeline
from voice.audio.wavio import read_wav

logger = logging.getLogger(__name__)


def format_turn(index: int, result: TurnResult) -> str:
    first_token = "n/a" if result.llm_first_token_s is None else f"{result.llm_first_token_s:.2f} s"
    first_audio = "n/a" if result.first_audio_s is None else f"{result.first_audio_s:.2f} s"
    return (
        f"Turn {index}: {result.user_text}\n"
        f"  bot: {result.reply_text}\n"
        f"  turn end after {result.turn_wait_ms:.0f} ms silence, "
        f"decision {result.turn_decision_s * 1000:.1f} ms, stt {result.stt_s:.2f} s, "
        f"llm first token {first_token}, llm total {result.llm_total_s:.2f} s, "
        f"tts {result.tts_s:.2f} s over {result.sentences} sentences, "
        f"first audio {first_audio} after turn end"
    )


def summarize(results: list[TurnResult]) -> dict:
    if not results:
        return {"turns": 0}
    first_audio = [r.first_audio_s for r in results if r.first_audio_s is not None]
    return {
        "turns": len(results),
        "median_first_audio_s": statistics.median(first_audio) if first_audio else None,
        "median_stt_s": statistics.median(r.stt_s for r in results),
        "median_llm_total_s": statistics.median(r.llm_total_s for r in results),
        "median_tts_s": statistics.median(r.tts_s for r in results),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a recorded WAV through the pipeline.")
    parser.add_argument("wav", help="16-bit mono WAV file")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument("--play", action="store_true", help="Play the bot's replies aloud")
    parser.add_argument("--tail-silence", type=float, default=2.0, help="Seconds of silence appended")
    parser.add_argument("--out", default=None, help="Write the turns and summary to this JSON file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    try:
        pipeline = build_pipeline(cfg)
        pipeline.load()
    except ConfigError as error:
        raise SystemExit(str(error))

    samples, rate = read_wav(args.wav)
    if rate != cfg.audio.sample_rate:
        raise SystemExit(f"{args.wav} is {rate} Hz, config needs {cfg.audio.sample_rate} Hz")

    pipeline.vad.reset()
    chunks = wav_chunks(samples, pipeline.vad.chunk_samples, rate, args.tail_silence)
    speculative = pipeline.speculative_stt()
    listen = utterances_from_chunks(
        chunks,
        pipeline.vad,
        pipeline.make_segmenter(),
        speculative.on_pause if speculative else None,
    )
    speak = functools.partial(play, cfg.audio) if args.play else (lambda samples, rate: None)

    results: list[TurnResult] = []

    def on_turn(result: TurnResult) -> None:
        results.append(result)
        print(format_turn(len(results), result))

    stt = speculative or pipeline.stt
    agent = VoiceAgent(listen, stt, pipeline.llm, pipeline.tts, speak, rate)
    agent.run(on_turn=on_turn)

    summary = summarize(results)
    print(f"\n{json.dumps(summary, indent=2)}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        providers = {
            "vad": cfg.vad.provider,
            "stt": cfg.stt.provider,
            "turn": cfg.turn.provider,
            "backchannel": cfg.backchannel.provider,
            "llm": cfg.llm.provider,
            "tts": cfg.tts.provider,
        }
        out.write_text(
            json.dumps(
                {
                    "wav": args.wav,
                    "providers": providers,
                    "turns": [dataclasses.asdict(r) for r in results],
                    "summary": summary,
                },
                indent=2,
            )
        )
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
