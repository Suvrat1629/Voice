import numpy as np
import pytest

from voice.stages.backchannel import NoBackchannel, create_backchannel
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
    with pytest.raises(ConfigError, match="Unknown backchannel provider 'pause'"):
        create_backchannel(BackchannelConfig(provider="pause"))
