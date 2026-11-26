import argparse
import logging

from voice.audio.devices import play, record
from voice.config import load_config
from voice.log import setup_logging

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Record from the mic and play it back.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    logger.info("Speak now")
    samples = record(cfg.audio, cfg.audio.hello_seconds)
    logger.info("Peak level %.3f", float(abs(samples).max()))
    play(cfg.audio, samples)
    logger.info("Done")


if __name__ == "__main__":
    main()
