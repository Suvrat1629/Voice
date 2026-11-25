import argparse
import logging

from voice.config import load_config
from voice.listener import detect_events, mic_chunks
from voice.log import setup_logging
from voice.segmenter import UtteranceEnd, UtteranceSegmenter
from voice.stt import FasterWhisperSTT
from voice.vad import SileroVAD
from voice.wavio import read_wav

logger = logging.getLogger(__name__)


def transcribe_files(stt: FasterWhisperSTT, paths: list[str]) -> None:
    for path in paths:
        samples, rate = read_wav(path)
        transcript = stt.transcribe(samples, rate)
        print(f"{path}: {transcript.text}")


def transcribe_live(stt: FasterWhisperSTT, cfg) -> None:
    vad = SileroVAD()
    if cfg.audio.sample_rate != vad.sample_rate:
        raise SystemExit(f"Silero VAD needs sample_rate = {vad.sample_rate}")
    segmenter = UtteranceSegmenter(cfg.vad, vad.chunk_samples, cfg.audio.sample_rate)

    logger.info("Listening, press Ctrl+C to stop")
    try:
        with mic_chunks(cfg.audio, vad.chunk_samples) as chunks:
            for event in detect_events(chunks, vad, segmenter):
                if isinstance(event, UtteranceEnd):
                    transcript = stt.transcribe(event.audio, cfg.audio.sample_rate)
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

    stt = FasterWhisperSTT(cfg.stt)
    stt.load()
    if args.files:
        transcribe_files(stt, args.files)
    else:
        transcribe_live(stt, cfg)


if __name__ == "__main__":
    main()
