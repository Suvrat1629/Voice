import pytest

from voice.config import AudioConfig, LoggingConfig, SttConfig, VadConfig, load_config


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
    assert cfg.vad == VadConfig()
    assert cfg.stt == SttConfig()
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
        load_config(write(tmp_path, "[tts]\nprovider = 'x'\n"))


def test_repo_config_has_vad_section():
    cfg = load_config("config.toml")
    assert cfg.vad.end_silence_ms == 700
    assert cfg.vad.threshold == 0.5


def test_vad_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[vad]\nend_silence_ms = 1200\n"))
    assert cfg.vad.end_silence_ms == 1200
    assert cfg.vad.threshold == 0.5


def test_repo_config_has_stt_section():
    cfg = load_config("config.toml")
    assert cfg.stt.model == "base.en"
    assert cfg.stt.condition_on_previous_text is False


def test_stt_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[stt]\nmodel = 'small.en'\n"))
    assert cfg.stt.model == "small.en"
    assert cfg.stt.beam_size == 5
