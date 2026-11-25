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


@dataclass(frozen=True)
class VadConfig:
    threshold: float = 0.5
    min_speech_ms: int = 96
    end_silence_ms: int = 700
    pre_roll_ms: int = 192


@dataclass(frozen=True)
class SttConfig:
    model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "en"
    beam_size: int = 5
    initial_prompt: str | None = None
    condition_on_previous_text: bool = False


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    file: str | None = "logs/voice.log"


@dataclass(frozen=True)
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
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
        "stt": SttConfig,
        "logging": LoggingConfig,
    }
    unknown_sections = set(raw) - set(sections)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")

    built = {
        name: _build(cls, raw.get(name, {}), name) for name, cls in sections.items()
    }
    return Config(**built)
