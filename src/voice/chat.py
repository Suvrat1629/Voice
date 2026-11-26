import argparse
import functools
import logging

from voice.agent import TurnResult, VoiceAgent
from voice.audio import play
from voice.config import load_config
from voice.listener import listen_for_utterance
from voice.llm import OpenAICompatibleLLM
from voice.log import setup_logging
from voice.stt import FasterWhisperSTT
from voice.tts import create_tts
from voice.vad import SileroVAD

logger = logging.getLogger(__name__)


def show_turn(result: TurnResult) -> None:
    print(f"You: {result.user_text}")
    print(f"Bot: {result.reply_text}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Talk to the conversation partner.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    vad = SileroVAD()
    if cfg.audio.sample_rate != vad.sample_rate:
        raise SystemExit(f"Silero VAD needs sample_rate = {vad.sample_rate}")

    stt = FasterWhisperSTT(cfg.stt)
    llm = OpenAICompatibleLLM(cfg.llm)
    tts = create_tts(cfg.tts)
    try:
        llm.load()
        stt.load()
        tts.load()
    except Exception as error:
        raise SystemExit(str(error))

    agent = VoiceAgent(
        listen=functools.partial(listen_for_utterance, cfg.audio, vad, cfg.vad),
        stt=stt,
        llm=llm,
        tts=tts,
        play=functools.partial(play, cfg.audio),
        sample_rate=cfg.audio.sample_rate,
    )
    print("Ready. Speak after this line, press Ctrl+C to stop. Use headphones.\n")
    agent.run(on_turn=show_turn)


if __name__ == "__main__":
    main()
