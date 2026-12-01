import argparse
import logging

from voice.agent import TurnResult
from voice.audio.aec import EchoCancelError
from voice.chat_session import ChatSession
from voice.config import load_config
from voice.errors import ConfigError
from voice.feedback import session_report
from voice.log import setup_logging
from voice.pipeline import build_pipeline
from voice.stages.llm import create_llm
from voice.ui import StatusLine, timing_line

logger = logging.getLogger(__name__)


def show_turn(result: TurnResult, detail: str = "") -> None:
    print(f"You: {result.user_text}")
    suffix = " [interrupted]" if result.interrupted else ""
    print(f"Bot: {result.reply_text}{suffix}")
    if detail:
        print(detail)
    print()


def show_feedback(conversation, llm_cfg, create=create_llm) -> None:
    sentences = [m["content"] for m in conversation.messages if m["role"] == "user"]
    report = session_report(llm_cfg, sentences, create)
    if report:
        print(f"\nSession feedback\n{report}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Talk to the conversation partner.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument("--save-dir", default=None, help="Save each utterance as a WAV here")
    parser.add_argument("--no-feedback", action="store_true", help="Skip the grammar summary at the end")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg.logging)

    try:
        pipeline = build_pipeline(cfg)
        pipeline.load()
    except ConfigError as error:
        raise SystemExit(str(error))

    try:
        talk(args, cfg, pipeline)
    except EchoCancelError as error:
        raise SystemExit(str(error))


def talk(args, cfg, pipeline) -> None:
    print("Ready. Speak after this line, press Ctrl+C to stop. Use headphones.\n")
    status = StatusLine()

    def on_turn(result: TurnResult) -> None:
        status.clear()
        show_turn(result, timing_line(result))

    session = ChatSession(cfg, pipeline, on_status=status.set, on_turn=on_turn, save_dir=args.save_dir)
    try:
        session.run()
    finally:
        status.clear()
    if not args.no_feedback and session.conversation is not None:
        show_feedback(session.conversation, cfg.llm)


if __name__ == "__main__":
    main()
