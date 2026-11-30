import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("config.toml")


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    hello_seconds: float = 3.0
    input_device: int | str | None = None
    output_device: int | str | None = None
    echo_cancel: bool = False


@dataclass(frozen=True)
class VadConfig:
    provider: str = "silero"
    threshold: float = 0.5
    min_speech_ms: int = 96
    pre_roll_ms: int = 192


@dataclass(frozen=True)
class TurnConfig:
    provider: str = "silence"
    end_silence_ms: int = 700
    barge_in_ms: int = 400
    ignore_reactions: bool = True
    max_reaction_ms: int = 2000
    hold_while_checking: bool = True
    speculate_after_ms: int = 300
    smart_turn_model: str = "models/smart-turn/smart-turn-v3.2-cpu.onnx"
    smart_turn_threshold: float = 0.9
    smart_turn_checks_ms: list[int] = field(default_factory=lambda: [200, 400, 600, 800, 1000, 1500])
    smart_turn_max_silence_ms: int = 2000


@dataclass(frozen=True)
class BackchannelConfig:
    provider: str = "none"
    min_pause_ms: int = 300
    max_pause_ms: int = 600
    min_speech_ms: int = 2500
    min_gap_s: float = 8.0
    falling_ratio: float = 0.5
    volume: float = 0.6
    phrases: list[str] = field(default_factory=lambda: ["Mm-hmm.", "Yeah.", "Right.", "I see."])


@dataclass(frozen=True)
class SttConfig:
    provider: str = "faster-whisper"
    model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "en"
    beam_size: int = 5
    initial_prompt: str | None = None
    condition_on_previous_text: bool = False


@dataclass(frozen=True)
class TtsConfig:
    provider: str = "kokoro"
    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx"
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin"
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.0
    kokoro_lang: str = "en-us"
    piper_voice_path: str = "models/piper/en_US-lessac-medium.onnx"


DEFAULT_SYSTEM_PROMPT = 'You are a friendly English conversation partner for a learner. Reply in 1-2 short sentences and always end with a question. If the learner makes a grammar mistake, respond to what they said by using the corrected form in your own words, talking about the learner ("you"), never repeating their sentence word for word. Check every sentence for mistakes, including plurals, verb tenses and prepositions. Examples: if the learner says "Yesterday I go to market", reply "Oh, you went to the market yesterday? What did you buy?". If the learner says "I have two brother", reply "You have two brothers? What are their names?". Never explain a grammar rule, never say "we don\'t say", and never mention that they made a mistake.'


@dataclass(frozen=True)
class LlmConfig:
    provider: str = "openai-compatible"
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "qwen/qwen3.8-27b"
    api_key_env: str = "GROQ_API_KEY"
    max_tokens: int = 120
    temperature: float = 0.3
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:3b"


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    file: str | None = "logs/voice.log"


@dataclass(frozen=True)
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    backchannel: BackchannelConfig = field(default_factory=BackchannelConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _build(section_cls, values: dict, section_name: str):
    known = {f.name for f in fields(section_cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in [{section_name}]: {sorted(unknown)}")
    return section_cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("rb") as f:
        raw = tomllib.load(f)

    sections = {
        "audio": AudioConfig,
        "vad": VadConfig,
        "turn": TurnConfig,
        "backchannel": BackchannelConfig,
        "stt": SttConfig,
        "llm": LlmConfig,
        "tts": TtsConfig,
        "logging": LoggingConfig,
    }
    unknown_sections = set(raw) - set(sections)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")

    built = {
        name: _build(cls, raw.get(name, {}), name) for name, cls in sections.items()
    }
    return Config(**built)
