import pytest

from voice.config import AudioConfig, LoggingConfig, load_config


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_repo_config_loads():
    cfg = load_config("config.toml")
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.channels == 1
    assert cfg.logging.level == "INFO"


def test_missing_sections_use_defaults(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.audio == AudioConfig()
    assert cfg.logging == LoggingConfig()


def test_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[audio]\nsample_rate = 8000\n"))
    assert cfg.audio.sample_rate == 8000
    assert cfg.audio.channels == 1


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown keys in \\[audio\\]"):
        load_config(write(tmp_path, "[audio]\nsample_rat = 8000\n"))


def test_unknown_section_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown config sections"):
        load_config(write(tmp_path, "[stt]\nprovider = 'x'\n"))
