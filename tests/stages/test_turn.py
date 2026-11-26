import numpy as np
import pytest

from voice.config import TurnConfig
from voice.errors import ConfigError
from voice.stages.turn import SilenceRule, create_end_of_turn

AUDIO = np.zeros(1600, dtype="float32")


def test_silence_rule_waits_for_the_configured_silence():
    rule = SilenceRule(TurnConfig(end_silence_ms=700))
    assert not rule.is_turn_over(AUDIO, 699)
    assert rule.is_turn_over(AUDIO, 700)
    assert rule.is_turn_over(AUDIO, 1500)


def test_silence_rule_ignores_the_audio():
    rule = SilenceRule(TurnConfig(end_silence_ms=300))
    assert rule.is_turn_over(np.ones(10, dtype="float32"), 300)
    assert rule.is_turn_over(AUDIO, 300)


def test_silence_rule_reset_is_harmless():
    rule = SilenceRule(TurnConfig(end_silence_ms=300))
    rule.reset()
    assert rule.is_turn_over(AUDIO, 300)


def test_factory_builds_the_silence_rule_by_default():
    assert isinstance(create_end_of_turn(TurnConfig()), SilenceRule)


def test_factory_rejects_unknown_provider_and_lists_choices():
    with pytest.raises(ConfigError, match=r"Unknown end-of-turn provider 'smart-turn'.*silence"):
        create_end_of_turn(TurnConfig(provider="smart-turn"))
