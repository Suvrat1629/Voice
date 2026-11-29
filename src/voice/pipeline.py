from dataclasses import dataclass

from voice.speculative import SpeculativeSTT
from voice.stages.backchannel import create_backchannel
from voice.config import Config, VadConfig
from voice.errors import ConfigError
from voice.stages.llm import create_llm
from voice.audio.segmenter import UtteranceSegmenter
from voice.stages.stt import create_stt
from voice.stages.tts import create_tts
from voice.stages.turn import create_end_of_turn
from voice.stages.vad import create_vad


@dataclass
class Pipeline:
    vad: object
    stt: object
    end_of_turn: object
    backchannel: object
    llm: object
    tts: object
    vad_cfg: VadConfig
    sample_rate: int
    speculate_after_ms: int = 0

    def make_segmenter(self) -> UtteranceSegmenter:
        return UtteranceSegmenter(
            self.vad_cfg,
            self.vad.chunk_samples,
            self.sample_rate,
            self.end_of_turn,
            self.backchannel,
            self.speculate_after_ms,
        )

    def speculative_stt(self) -> SpeculativeSTT | None:
        if not self.speculate_after_ms:
            return None
        return SpeculativeSTT(self.stt, self.sample_rate)

    def load(self) -> None:
        self.llm.load()
        self.stt.load()
        self.tts.load()


def build_pipeline(cfg: Config) -> Pipeline:
    vad = create_vad(cfg.vad)
    if cfg.audio.sample_rate != vad.sample_rate:
        raise ConfigError(
            f"The {cfg.vad.provider} VAD needs sample_rate = {vad.sample_rate}, "
            f"config has {cfg.audio.sample_rate}"
        )
    return Pipeline(
        vad=vad,
        stt=create_stt(cfg.stt),
        end_of_turn=create_end_of_turn(cfg.turn),
        backchannel=create_backchannel(cfg.backchannel, cfg.audio.sample_rate),
        llm=create_llm(cfg.llm),
        tts=create_tts(cfg.tts),
        vad_cfg=cfg.vad,
        sample_rate=cfg.audio.sample_rate,
        speculate_after_ms=cfg.turn.speculate_after_ms,
    )
