import pytest

from voice.stages.backchannel import NoBackchannel
from voice.config import (
    BackchannelConfig,
    LlmConfig,
    SttConfig,
    TtsConfig,
    TurnConfig,
    VadConfig,
)
from voice.stages.interfaces import STT, TTS, VAD, Backchannel, EndOfTurn, LLM
from voice.stages.llm import OllamaLLM, OpenAICompatibleLLM
from voice.stages.stt import FasterWhisperSTT
from voice.stages.tts import KokoroTTS, PiperTTS
from voice.stages.turn import SilenceRule
from voice.stages.vad import SileroVAD


def test_silero_is_a_vad():
    assert isinstance(SileroVAD(VadConfig()), VAD)


def test_faster_whisper_is_an_stt():
    assert isinstance(FasterWhisperSTT(SttConfig()), STT)


def test_silence_rule_is_an_end_of_turn_stage():
    assert isinstance(SilenceRule(TurnConfig()), EndOfTurn)


def test_no_backchannel_is_a_backchannel_stage():
    assert isinstance(NoBackchannel(BackchannelConfig()), Backchannel)


@pytest.mark.parametrize("cls", [OpenAICompatibleLLM, OllamaLLM])
def test_llm_providers_are_llms(cls):
    assert isinstance(cls(LlmConfig()), LLM)


@pytest.mark.parametrize("cls", [KokoroTTS, PiperTTS])
def test_tts_providers_are_tts(cls):
    assert isinstance(cls(TtsConfig()), TTS)


def test_a_class_missing_a_method_is_not_a_stage():
    class NotAnSTT:
        def load(self):
            pass

    assert not isinstance(NotAnSTT(), STT)
