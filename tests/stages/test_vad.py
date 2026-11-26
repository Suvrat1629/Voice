import numpy as np
import pytest

from voice.stages.vad import SileroVAD


@pytest.fixture(scope="module")
def vad():
    return SileroVAD()


def test_constants():
    assert SileroVAD.chunk_samples == 512
    assert SileroVAD.sample_rate == 16000


def test_silence_has_low_probability(vad):
    vad.reset()
    assert vad.probability(np.zeros(512, dtype="float32")) < 0.1


def test_probability_is_between_zero_and_one(vad):
    vad.reset()
    noise = (np.random.default_rng(0).standard_normal(512) * 0.1).astype("float32")
    assert 0.0 <= vad.probability(noise) <= 1.0


def test_wrong_chunk_size_raises(vad):
    with pytest.raises(ValueError, match="512 samples"):
        vad.probability(np.zeros(100, dtype="float32"))


def test_stereo_chunk_raises(vad):
    with pytest.raises(ValueError):
        vad.probability(np.zeros((512, 2), dtype="float32"))


def test_factory_builds_silero():
    from voice.config import VadConfig
    from voice.stages.vad import create_vad

    assert isinstance(create_vad(VadConfig()), SileroVAD)


def test_factory_rejects_unknown_provider():
    from voice.config import VadConfig
    from voice.errors import ConfigError
    from voice.stages.vad import create_vad

    with pytest.raises(ConfigError, match="Unknown VAD provider 'webrtc'"):
        create_vad(VadConfig(provider="webrtc"))
