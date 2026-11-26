import numpy as np
import pytest

from voice.audio.wavio import read_wav, write_wav


def test_round_trip_preserves_samples_and_rate(tmp_path):
    samples = np.sin(np.linspace(0, 20, 1600)).astype("float32") * 0.5
    path = tmp_path / "a.wav"
    write_wav(path, samples, 16000)

    loaded, rate = read_wav(path)

    assert rate == 16000
    assert loaded.shape == samples.shape
    assert np.allclose(loaded, samples, atol=1 / 32767)


def test_write_creates_parent_directories(tmp_path):
    path = tmp_path / "x" / "y" / "a.wav"
    write_wav(path, np.zeros(100, dtype="float32"), 16000)
    assert path.exists()


def test_write_accepts_column_shaped_input(tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, np.zeros((100, 1), dtype="float32"), 16000)
    loaded, _ = read_wav(path)
    assert loaded.shape == (100,)


def test_write_clips_out_of_range_values(tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, np.array([2.0, -2.0], dtype="float32"), 16000)
    loaded, _ = read_wav(path)
    assert np.allclose(loaded, [1.0, -1.0])


def test_read_rejects_stereo(tmp_path):
    import wave

    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 20)
    with pytest.raises(ValueError, match="16-bit mono"):
        read_wav(path)
