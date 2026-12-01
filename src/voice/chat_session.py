import datetime
import logging
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from voice.agent import TurnResult, VoiceAgent
from voice.audio.clips import BackchannelClips
from voice.audio.devices import Speaker
from voice.audio.aec import EchoProcessor
from voice.audio.session import Listener, MicSource
from voice.audio.wavio import write_wav
from voice.config import Config
from voice.errors import InputExhausted
from voice.interruptions import make_interruption_check
from voice.pipeline import Pipeline
from voice.ui import status_for

logger = logging.getLogger(__name__)

POLL_S = 0.1


class StoppableSource:
    def __init__(self, source, stopped: threading.Event, muted: threading.Event | None = None) -> None:
        self._source = source
        self._stopped = stopped
        self._muted = muted or threading.Event()

    def get(self, timeout: float | None = None):
        while True:
            if self._stopped.is_set():
                raise InputExhausted
            wait = POLL_S if timeout is None else min(timeout, POLL_S)
            chunk = self._source.get(wait)
            if chunk is not None and self._muted.is_set():
                chunk = np.zeros_like(chunk)
            if chunk is not None or timeout is not None:
                return chunk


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


class ChatSession:
    def __init__(
        self,
        cfg: Config,
        pipeline: Pipeline,
        on_status: Callable[[str], None] | None = None,
        on_turn: Callable[[TurnResult], None] | None = None,
        save_dir: str | None = None,
    ) -> None:
        self._cfg = cfg
        self._pipeline = pipeline
        self._on_status = on_status or (lambda text: None)
        self._on_turn = on_turn or (lambda result: None)
        self._save_dir = save_dir
        self._stopped = threading.Event()
        self._muted = threading.Event()
        self._speaker: Speaker | None = None
        self.conversation = None

    def stop(self) -> None:
        self._stopped.set()
        if self._speaker is not None:
            self._speaker.stop()

    def set_muted(self, muted: bool) -> None:
        if muted:
            self._muted.set()
        else:
            self._muted.clear()

    def _handle_event(self, event) -> None:
        text = status_for(event)
        if text:
            self._on_status(text)

    def _play(self, samples, rate) -> None:
        self._on_status("speaking...")
        self._speaker.play(samples, rate)

    def _handle_turn(self, result: TurnResult) -> None:
        self._on_turn(result)
        self._on_status("listening...")

    def run(self) -> None:
        cfg, pipeline = self._cfg, self._pipeline
        echo = EchoProcessor(cfg.audio.sample_rate) if cfg.audio.echo_cancel else None
        reference = echo.push_reference if echo else None
        with MicSource(cfg.audio, pipeline.vad.chunk_samples, processor=echo) as mic:
            self._speaker = Speaker(cfg.audio, reference=reference)
            on_cue = None
            if cfg.backchannel.provider != "none":
                clips = BackchannelClips(
                    pipeline.tts,
                    Speaker(cfg.audio, volume=cfg.backchannel.volume, reference=reference),
                    cfg.backchannel.phrases,
                )
                clips.load()
                on_cue = clips.play
            is_interruption = None
            if cfg.turn.ignore_reactions:
                is_interruption = make_interruption_check(pipeline.stt, cfg.audio.sample_rate)
            speculative = pipeline.speculative_stt()
            listener = Listener(
                StoppableSource(mic, self._stopped, self._muted),
                pipeline.vad,
                pipeline.make_segmenter,
                cfg.vad,
                cfg.turn,
                cfg.audio.sample_rate,
                is_interruption=is_interruption,
                hold=self._speaker.hold if cfg.turn.hold_while_checking else None,
                on_cue=on_cue,
                on_pause=speculative.on_pause if speculative else None,
                on_event=self._handle_event,
            )
            listen = listener.listen
            if self._save_dir:
                listen = save_utterances(listen, self._save_dir, cfg.audio.sample_rate)
            agent = VoiceAgent(
                listen=listen,
                stt=speculative or pipeline.stt,
                llm=pipeline.llm,
                tts=pipeline.tts,
                play=self._play,
                sample_rate=cfg.audio.sample_rate,
                watch=listener.watch_for_interruption,
                stop_playback=self._speaker.stop,
            )
            self.conversation = agent.conversation
            self._on_status("listening...")
            agent.run(on_turn=self._handle_turn)
