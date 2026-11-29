import dataclasses

import numpy as np
import pytest

from voice.stages.backchannel import NoBackchannel
from voice.config import BackchannelConfig, Config, LlmConfig, TtsConfig, TurnConfig, VadConfig
from voice.errors import ConfigError
from voice.stages.llm import OllamaLLM, OpenAICompatibleLLM
from voice.pipeline import Pipeline, build_pipeline
from voice.audio.segmenter import UtteranceEnd
from voice.stages.stt import FasterWhisperSTT
from voice.stages.tts import KokoroTTS, PiperTTS
from voice.stages.turn import SilenceRule
from voice.stages.vad import SileroVAD


class Loadable:
    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def load(self):
        self.calls.append(self.name)


def test_default_config_builds_the_default_providers():
    pipeline = build_pipeline(Config())
    assert isinstance(pipeline.vad, SileroVAD)
    assert isinstance(pipeline.stt, FasterWhisperSTT)
    assert isinstance(pipeline.end_of_turn, SilenceRule)
    assert isinstance(pipeline.backchannel, NoBackchannel)
    assert type(pipeline.llm) is OpenAICompatibleLLM
    assert isinstance(pipeline.tts, KokoroTTS)


def test_providers_are_chosen_by_config_only():
    cfg = dataclasses.replace(
        Config(), llm=LlmConfig(provider="ollama"), tts=TtsConfig(provider="piper")
    )
    pipeline = build_pipeline(cfg)
    assert isinstance(pipeline.llm, OllamaLLM)
    assert isinstance(pipeline.tts, PiperTTS)


@pytest.mark.parametrize(
    "section, value",
    [
        ("vad", VadConfig(provider="x")),
        ("turn", TurnConfig(provider="x")),
        ("backchannel", BackchannelConfig(provider="x")),
    ],
)
def test_an_unknown_provider_in_any_stage_is_a_config_error(section, value):
    cfg = dataclasses.replace(Config(), **{section: value})
    with pytest.raises(ConfigError, match="Unknown"):
        build_pipeline(cfg)


def test_sample_rate_mismatch_with_the_vad_is_a_config_error():
    from voice.config import AudioConfig

    cfg = dataclasses.replace(Config(), audio=AudioConfig(sample_rate=44100))
    with pytest.raises(ConfigError, match="sample_rate = 16000"):
        build_pipeline(cfg)


def test_pipeline_carries_the_sample_rate_and_vad_config():
    pipeline = build_pipeline(Config())
    assert pipeline.sample_rate == 16000
    assert pipeline.vad_cfg == VadConfig()


def test_make_segmenter_uses_the_pipelines_end_of_turn_rule():
    cfg = dataclasses.replace(Config(), turn=TurnConfig(end_silence_ms=320))
    pipeline = build_pipeline(cfg)
    segmenter = pipeline.make_segmenter()

    events = []
    chunk = np.zeros(512, dtype="float32")
    for p in [0.9] * 5 + [0.0] * 10:
        events.extend(segmenter.feed(chunk, p))

    assert isinstance(events[-1], UtteranceEnd)
    assert events[-1].silence_ms == pytest.approx(320)


def test_make_segmenter_returns_a_new_segmenter_each_time():
    pipeline = build_pipeline(Config())
    assert pipeline.make_segmenter() is not pipeline.make_segmenter()


def test_load_loads_the_llm_stt_and_tts():
    calls = []
    pipeline = Pipeline(
        vad=None,
        stt=Loadable(calls, "stt"),
        end_of_turn=None,
        backchannel=None,
        llm=Loadable(calls, "llm"),
        tts=Loadable(calls, "tts"),
        vad_cfg=VadConfig(),
        sample_rate=16000,
    )
    pipeline.load()
    assert sorted(calls) == ["llm", "stt", "tts"]
    assert calls[0] == "llm"


def test_speculative_stt_exists_only_when_enabled():
    from voice.speculative import SpeculativeSTT

    base = dict(
        vad=None, stt=object(), end_of_turn=None, backchannel=None, llm=None, tts=None,
        vad_cfg=VadConfig(), sample_rate=16000,
    )
    assert Pipeline(**base).speculative_stt() is None
    assert isinstance(Pipeline(**base, speculate_after_ms=300).speculative_stt(), SpeculativeSTT)


def test_build_pipeline_takes_the_speculation_setting_from_the_config():
    from voice.config import Config, TurnConfig

    cfg = Config(turn=TurnConfig(speculate_after_ms=250))
    assert build_pipeline(cfg).speculate_after_ms == 250
