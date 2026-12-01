import argparse
import logging

from voice.config import load_config
from voice.errors import ConfigError
from voice.audio.listener import detect_events
from voice.audio.session import mic_chunks
from voice.log import setup_logging
from voice.pipeline import Pipeline, build_pipeline
from voice.audio.segmenter import UtteranceEnd
from voice.audio.wavio import read_wav

logger = logging.getLogger(__name__)


def transcribe_files(pipeline: Pipeline, paths: list[str]) -> None:
    for path in paths:
        samples, rate = read_wav(path)
        transcript = pipeline.stt.transcribe(samples, rate)
        print(f"{path}: {transcript.text}")


def transcribe_live(pipeline: Pipeline, cfg) -> None:
    segmenter = pipeline.make_segmenter()
    logger.info("Listening, press Ctrl+C to stop")
    try:
        with mic_chunks(cfg.audio, pipeline.vad.chunk_samples) as chunks:
            for event in detect_events(chunks, pipeline.vad, segmenter):
                if isinstance(event, UtteranceEnd):
                    transcript = pipeline.stt.transcribe(event.audio, cfg.audio.sample_rate)
                    print(f"> {transcript.text}")
    except KeyboardInterrupt:
        logger.info("Stopped")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe WAV files, or speech from the mic.")
    parser.add_argument("files", nargs="*", help="WAV files to transcribe; omit to use the mic")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    try:
        pipeline = build_pipeline(cfg)
    except ConfigError as error:
        raise SystemExit(str(error))
    pipeline.stt.load()
    if args.files:
        transcribe_files(pipeline, args.files)
    else:
        transcribe_live(pipeline, cfg)


if __name__ == "__main__":
    main()
