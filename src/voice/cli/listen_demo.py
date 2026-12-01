import argparse
import logging
from datetime import datetime
from pathlib import Path

from voice.config import load_config
from voice.errors import ConfigError
from voice.audio.listener import detect_events
from voice.audio.session import mic_chunks
from voice.log import setup_logging
from voice.pipeline import build_pipeline
from voice.audio.segmenter import SpeechStart, UtteranceEnd
from voice.audio.wavio import write_wav

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print speech start/end events from the mic.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument("--save-dir", default=None, help="Save each utterance as a WAV here")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    try:
        pipeline = build_pipeline(cfg)
    except ConfigError as error:
        raise SystemExit(str(error))
    segmenter = pipeline.make_segmenter()

    logger.info("Listening, press Ctrl+C to stop")
    try:
        with mic_chunks(cfg.audio, pipeline.vad.chunk_samples) as chunks:
            for event in detect_events(chunks, pipeline.vad, segmenter):
                if isinstance(event, SpeechStart):
                    logger.info("Speech started")
                elif isinstance(event, UtteranceEnd):
                    seconds = len(event.audio) / cfg.audio.sample_rate
                    logger.info("Utterance ended: %.2f s of audio", seconds)
                    if args.save_dir:
                        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".wav"
                        write_wav(Path(args.save_dir) / name, event.audio, cfg.audio.sample_rate)
    except KeyboardInterrupt:
        logger.info("Stopped")


if __name__ == "__main__":
    main()
