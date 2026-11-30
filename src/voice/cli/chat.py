import argparse
import datetime
import logging
from pathlib import Path

from voice.agent import TurnResult, VoiceAgent
from voice.audio.clips import BackchannelClips
from voice.audio.devices import Speaker
from voice.audio.echo import EchoCancelError, echo_session
from voice.config import load_config
from voice.errors import ConfigError
from voice.feedback import session_report
from voice.interruptions import make_interruption_check
from voice.audio.session import Listener, MicSource
from voice.audio.wavio import write_wav
from voice.log import setup_logging
from voice.pipeline import build_pipeline
from voice.stages.llm import create_llm
from voice.ui import StatusLine, status_for, timing_line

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


def save_utterances(listen, directory: str, sample_rate: int):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    def wrapped():
        utterance = listen()
        name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".wav"
        write_wav(folder / name, utterance.audio, sample_rate)
        logger.info("Saved utterance to %s", folder / name)
        return utterance

    return wrapped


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

    def on_event(event) -> None:
        text = status_for(event)
        if text:
            status.set(text)

    def on_turn(result: TurnResult) -> None:
        status.clear()
        show_turn(result, timing_line(result))
        status.set("listening...")

    def play(samples, rate) -> None:
        status.set("speaking...")
        speaker.play(samples, rate)

    with echo_session(cfg.audio) as echo, MicSource(
        cfg.audio, pipeline.vad.chunk_samples, node=echo.source if echo else None
    ) as source:
        sink = echo.sink if echo else None
        speaker = Speaker(cfg.audio, node=sink)
        on_cue = None
        if cfg.backchannel.provider != "none":
            clips = BackchannelClips(
                pipeline.tts,
                Speaker(cfg.audio, volume=cfg.backchannel.volume, node=sink),
                cfg.backchannel.phrases,
            )
            clips.load()
            on_cue = clips.play
        is_interruption = None
        if cfg.turn.ignore_reactions:
            is_interruption = make_interruption_check(pipeline.stt, cfg.audio.sample_rate)
        speculative = pipeline.speculative_stt()
        listener = Listener(
            source,
            pipeline.vad,
            pipeline.make_segmenter,
            cfg.vad,
            cfg.turn,
            cfg.audio.sample_rate,
            is_interruption=is_interruption,
            hold=speaker.hold if cfg.turn.hold_while_checking else None,
            on_cue=on_cue,
            on_pause=speculative.on_pause if speculative else None,
            on_event=on_event,
        )
        listen = listener.listen
        if args.save_dir:
            listen = save_utterances(listen, args.save_dir, cfg.audio.sample_rate)
        agent = VoiceAgent(
            listen=listen,
            stt=speculative or pipeline.stt,
            llm=pipeline.llm,
            tts=pipeline.tts,
            play=play,
            sample_rate=cfg.audio.sample_rate,
            watch=listener.watch_for_interruption,
            stop_playback=speaker.stop,
        )
        status.set("listening...")
        agent.run(on_turn=on_turn)
        status.clear()

    if not args.no_feedback:
        show_feedback(agent.conversation, cfg.llm)


if __name__ == "__main__":
    main()
