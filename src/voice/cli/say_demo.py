import argparse

from voice.audio.devices import play
from voice.config import load_config
from voice.log import setup_logging
from voice.stages.tts import create_tts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Speak a piece of text.")
    parser.add_argument("text", help="Text to speak")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    speech = create_tts(cfg.tts).synthesize(args.text)
    if speech is None:
        raise SystemExit("Nothing to say")
    play(cfg.audio, speech.samples, speech.sample_rate)


if __name__ == "__main__":
    main()
