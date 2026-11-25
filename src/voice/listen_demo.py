import argparse
import logging
from datetime import datetime
from pathlib import Path

from voice.config import load_config
from voice.listener import detect_events, mic_chunks
from voice.log import setup_logging
from voice.segmenter import SpeechStart, UtteranceEnd, UtteranceSegmenter
from voice.vad import SileroVAD
from voice.wavio import write_wav

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print speech start/end events from the mic.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument("--save-dir", default=None, help="Save each utterance as a WAV here")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    vad = SileroVAD()
    if cfg.audio.sample_rate != vad.sample_rate:
        raise SystemExit(f"Silero VAD needs sample_rate = {vad.sample_rate}")
    segmenter = UtteranceSegmenter(cfg.vad, vad.chunk_samples, cfg.audio.sample_rate)

    logger.info("Listening, press Ctrl+C to stop")
    try:
        with mic_chunks(cfg.audio, vad.chunk_samples) as chunks:
            for event in detect_events(chunks, vad, segmenter):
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
