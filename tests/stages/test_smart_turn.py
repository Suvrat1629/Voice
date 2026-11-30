from pathlib import Path

import numpy as np
import pytest

from voice.stages.smart_turn import DEFAULT_MODEL, SmartTurnModel, fit_window, log_mel, mel_filters

SECONDS = 16000


def test_filter_bank_has_one_column_per_mel_bin_and_no_negative_weights():
    bank = mel_filters()
    assert bank.shape == (201, 80)
    assert bank.min() >= 0
    assert (bank.sum(axis=0) > 0).all()


def test_short_audio_is_padded_at_the_front_not_the_back():
    out = fit_window(np.ones(100, dtype="float32"))
    assert len(out) == 8 * SECONDS
    assert out[:-100].sum() == 0
    assert out[-100:].tolist() == [1.0] * 100


def test_long_audio_keeps_only_the_last_eight_seconds():
    audio = np.arange(10 * SECONDS, dtype="float32")
    out = fit_window(audio)
    assert out[-1] == audio[-1]
    assert out[0] == audio[2 * SECONDS]


def test_features_have_the_shape_the_model_expects():
    assert log_mel(np.random.default_rng(0).normal(size=SECONDS)).shape == (80, 800)


def test_features_do_not_depend_on_the_loudness_of_the_clip():
    audio = np.random.default_rng(1).normal(size=3 * SECONDS).astype("float32")
    assert np.abs(log_mel(audio) - log_mel(audio * 0.05)).max() < 1e-3


def test_features_stay_inside_the_expected_range():
    features = log_mel(np.random.default_rng(2).normal(size=SECONDS))
    assert features.max() <= 2.0 + 1e-6
    assert features.max() - features.min() <= 2.0 + 1e-6


@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Smart Turn model not downloaded")
def test_the_model_returns_a_probability():
    model = SmartTurnModel()
    p = model.probability(np.random.default_rng(3).normal(0, 0.05, 2 * SECONDS).astype("float32"))
    assert 0.0 <= p <= 1.0
