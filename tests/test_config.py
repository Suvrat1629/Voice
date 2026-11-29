import pytest

from voice.config import (
    DEFAULT_SYSTEM_PROMPT,
    AudioConfig,
    BackchannelConfig,
    LlmConfig,
    LoggingConfig,
    SttConfig,
    TtsConfig,
    TurnConfig,
    VadConfig,
    load_config,
)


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
    assert cfg.turn == TurnConfig()
    assert cfg.backchannel == BackchannelConfig()
    assert cfg.stt == SttConfig()
    assert cfg.llm == LlmConfig()
    assert cfg.tts == TtsConfig()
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
        load_config(write(tmp_path, "[bogus]\nprovider = 'x'\n"))


def test_repo_config_has_vad_section():
    cfg = load_config("config.toml")
    assert cfg.turn.end_silence_ms == 700
    assert cfg.vad.threshold == 0.5


def test_vad_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[vad]\nthreshold = 0.35\n"))
    assert cfg.vad.threshold == 0.35
    assert cfg.vad.min_speech_ms == 96


def test_turn_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[turn]\nend_silence_ms = 1200\n"))
    assert cfg.turn.end_silence_ms == 1200
    assert cfg.turn.provider == "silence"


def test_end_silence_no_longer_lives_in_the_vad_section(tmp_path):
    with pytest.raises(ValueError, match="Unknown keys in \\[vad\\]"):
        load_config(write(tmp_path, "[vad]\nend_silence_ms = 1200\n"))


def test_every_stage_has_a_provider_in_the_repo_config():
    cfg = load_config("config.toml")
    assert cfg.vad.provider == "silero"
    assert cfg.stt.provider == "faster-whisper"
    assert cfg.turn.provider == "silence"
    assert cfg.backchannel.provider == "pause"
    assert cfg.llm.provider == "openai-compatible"
    assert cfg.tts.provider == "kokoro"


def test_ollama_settings_are_in_the_repo_config():
    cfg = load_config("config.toml")
    assert cfg.llm.ollama_base_url == "http://localhost:11434/v1"
    assert cfg.llm.ollama_model


def test_repo_config_has_stt_section():
    cfg = load_config("config.toml")
    assert cfg.stt.model == "base.en"
    assert cfg.stt.condition_on_previous_text is False


def test_stt_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[stt]\nmodel = 'small.en'\n"))
    assert cfg.stt.model == "small.en"
    assert cfg.stt.beam_size == 5


def test_repo_config_has_llm_section():
    cfg = load_config("config.toml")
    assert cfg.llm.api_key_env == "GROQ_API_KEY"
    assert cfg.llm.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_llm_values_override_defaults(tmp_path):
    cfg = load_config(write(tmp_path, "[llm]\nmodel = 'other'\n"))
    assert cfg.llm.model == "other"
    assert cfg.llm.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_repo_config_has_tts_section():
    cfg = load_config("config.toml")
    assert cfg.tts.provider == "kokoro"
    assert cfg.tts.kokoro_voice == "af_heart"
    assert cfg.tts.piper_voice_path.endswith("en_US-lessac-medium.onnx")


def test_reaction_settings_have_defaults_and_can_be_changed(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.turn.ignore_reactions is True
    assert cfg.turn.max_reaction_ms == 2000
    cfg = load_config(write(tmp_path, "[turn]\nignore_reactions = false\nmax_reaction_ms = 900\n"))
    assert cfg.turn.ignore_reactions is False
    assert cfg.turn.max_reaction_ms == 900
    assert load_config(write(tmp_path, "")).turn.hold_while_checking is True
    off = load_config(write(tmp_path, "[turn]\nhold_while_checking = false\n"))
    assert off.turn.hold_while_checking is False


def test_backchannel_settings_have_defaults_and_can_be_changed(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.backchannel.provider == "none"
    assert cfg.backchannel.min_pause_ms == 300
    assert cfg.backchannel.max_pause_ms == 600
    assert "Mm-hmm." in cfg.backchannel.phrases
    cfg = load_config(write(tmp_path, '[backchannel]\nmin_gap_s = 3.5\nphrases = ["Yeah."]\n'))
    assert cfg.backchannel.min_gap_s == 3.5
    assert cfg.backchannel.phrases == ["Yeah."]


def test_the_repo_config_keeps_the_pause_window_inside_the_turn_end():
    cfg = load_config("config.toml")
    assert cfg.backchannel.max_pause_ms < cfg.turn.end_silence_ms


def test_speculation_setting_has_a_default_and_can_be_turned_off(tmp_path):
    assert load_config(write(tmp_path, "")).turn.speculate_after_ms == 300
    assert load_config("config.toml").turn.speculate_after_ms == 300
    off = load_config(write(tmp_path, "[turn]\nspeculate_after_ms = 0\n"))
    assert off.turn.speculate_after_ms == 0


def test_speculation_starts_before_the_turn_ends():
    cfg = load_config("config.toml")
    assert 0 < cfg.turn.speculate_after_ms < cfg.turn.end_silence_ms
