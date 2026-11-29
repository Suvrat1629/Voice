import numpy as np
import pytest

from voice.stages.backchannel import NoBackchannel, PauseEnergyRule, create_backchannel
from voice.config import BackchannelConfig
from voice.errors import ConfigError


def test_no_backchannel_never_fires():
    rule = NoBackchannel(BackchannelConfig())
    audio = np.ones(16000, dtype="float32")
    assert not any(rule.should_backchannel(audio, ms) for ms in (0, 300, 600, 5000))


def test_reset_is_harmless():
    NoBackchannel(BackchannelConfig()).reset()


def test_default_provider_is_none():
    assert isinstance(create_backchannel(BackchannelConfig()), NoBackchannel)


def test_unknown_provider_is_rejected():
    with pytest.raises(ConfigError, match="Unknown backchannel provider 'bogus'"):
        create_backchannel(BackchannelConfig(provider="bogus"))


RATE = 16000


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def speech(seconds, level=0.1):
    return np.full(int(seconds * RATE), level, dtype="float32")


def with_pause(speech_audio, pause_ms):
    return np.concatenate([speech_audio, np.zeros(int(pause_ms * RATE / 1000), dtype="float32")])


def make_rule(clock=None, **overrides):
    cfg = BackchannelConfig(provider="pause", **overrides)
    return PauseEnergyRule(cfg, RATE, clock or Clock())


def test_the_pause_provider_is_created_with_the_sample_rate():
    rule = create_backchannel(BackchannelConfig(provider="pause"), 16000)
    assert isinstance(rule, PauseEnergyRule)


def test_fires_inside_the_pause_window_after_enough_speech():
    rule = make_rule()
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)


def test_does_not_fire_before_the_pause_is_long_enough():
    rule = make_rule()
    assert not rule.should_backchannel(with_pause(speech(3), 200), 200)


def test_does_not_fire_after_the_pause_window():
    rule = make_rule()
    assert not rule.should_backchannel(with_pause(speech(3), 650), 650)


def test_does_not_fire_after_too_little_speech():
    rule = make_rule()
    assert not rule.should_backchannel(with_pause(speech(1), 320), 320)


def test_fires_only_once_per_pause():
    rule = make_rule()
    fired = [rule.should_backchannel(with_pause(speech(3), ms), ms) for ms in range(300, 601, 32)]
    assert fired.count(True) == 1


def test_waits_the_minimum_gap_between_backchannels():
    clock = Clock()
    rule = make_rule(clock)
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)
    rule.reset()
    clock.now += 3
    assert not rule.should_backchannel(with_pause(speech(3), 320), 320)
    clock.now += 6
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)


def test_a_new_pause_in_the_same_utterance_can_fire_again_after_the_gap():
    clock = Clock()
    rule = make_rule(clock)
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)
    assert not rule.should_backchannel(with_pause(speech(3), 64), 64)
    clock.now += 10
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)


def test_does_not_fire_when_the_voice_is_fading_out():
    fading = np.concatenate([speech(2.5, 0.2), speech(0.3, 0.02)])
    rule = make_rule()
    assert not rule.should_backchannel(with_pause(fading, 320), 320)


def test_fires_when_the_voice_is_steady():
    rule = make_rule()
    assert rule.should_backchannel(with_pause(speech(3, 0.2), 320), 320)


def test_silent_earlier_audio_is_not_treated_as_falling():
    quiet_then_loud = np.concatenate([speech(2.5, 0.0), speech(0.4, 0.2)])
    rule = make_rule()
    assert rule.should_backchannel(with_pause(quiet_then_loud, 320), 320)


def test_reset_clears_the_pause_state_but_not_the_gap_timer():
    clock = Clock()
    rule = make_rule(clock)
    assert rule.should_backchannel(with_pause(speech(3), 320), 320)
    rule.reset()
    assert not rule.should_backchannel(with_pause(speech(3), 320), 320)


def test_the_thresholds_come_from_the_config():
    rule = make_rule(min_pause_ms=100, max_pause_ms=200, min_speech_ms=500)
    assert rule.should_backchannel(with_pause(speech(1), 120), 120)
    assert not rule.should_backchannel(with_pause(speech(1), 320), 320)
