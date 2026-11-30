import numpy as np
import pytest

from voice.config import TurnConfig
from voice.errors import ConfigError
from voice.stages.turn import SilenceRule, SmartTurn, create_end_of_turn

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
    with pytest.raises(ConfigError, match=r"Unknown end-of-turn provider 'magic'.*silence.*smart-turn"):
        create_end_of_turn(TurnConfig(provider="magic"))


class FakeModel:
    def __init__(self, *probabilities):
        self.probabilities = list(probabilities)
        self.calls = 0

    def probability(self, audio):
        self.calls += 1
        return self.probabilities.pop(0)


def smart(model, **overrides):
    cfg = TurnConfig(provider="smart-turn", smart_turn_threshold=0.9, **overrides)
    return SmartTurn(cfg, model=model)


def test_smart_turn_does_not_ask_the_model_before_the_first_check():
    model = FakeModel()
    rule = smart(model)
    assert not rule.is_turn_over(AUDIO, 100)
    assert model.calls == 0


def test_smart_turn_ends_the_turn_when_the_model_is_confident():
    rule = smart(FakeModel(0.95))
    assert rule.is_turn_over(AUDIO, 200)


def test_smart_turn_keeps_waiting_when_the_model_is_not_confident():
    rule = smart(FakeModel(0.5, 0.6))
    assert not rule.is_turn_over(AUDIO, 200)
    assert not rule.is_turn_over(AUDIO, 400)


def test_smart_turn_asks_once_per_check_not_once_per_chunk():
    model = FakeModel(0.1, 0.1)
    rule = smart(model)
    for silence in (200, 232, 264, 296, 400, 432):
        rule.is_turn_over(AUDIO, silence)
    assert model.calls == 2


def test_smart_turn_ends_the_turn_after_the_maximum_silence_without_asking():
    model = FakeModel()
    rule = smart(model, smart_turn_max_silence_ms=1500)
    assert rule.is_turn_over(AUDIO, 1500)
    assert model.calls == 0


def test_smart_turn_starts_over_after_reset():
    model = FakeModel(0.1, 0.1)
    rule = smart(model)
    rule.is_turn_over(AUDIO, 200)
    rule.reset()
    rule.is_turn_over(AUDIO, 200)
    assert model.calls == 2


def test_factory_builds_smart_turn_from_the_config():
    pytest.importorskip("onnxruntime")
    from pathlib import Path

    if not Path(TurnConfig().smart_turn_model).exists():
        pytest.skip("Smart Turn model not downloaded")
    assert isinstance(create_end_of_turn(TurnConfig(provider="smart-turn")), SmartTurn)
