import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path

from voice.config import LlmConfig

CHECK_TIMEOUT_S = 15
OLLAMA_HELP = "Needs Ollama running on this computer with the model {model} (ollama pull {model})."


@dataclass(frozen=True)
class Preset:
    name: str
    values: dict[str, str]
    needs_key: bool
    help: str


PRESETS = {
    "groq": Preset(
        "Groq (free key)",
        {
            "provider": "openai-compatible",
            "base_url": "https://api.groq.com/openai/v1",
            "model": "qwen/qwen3.8-27b",
            "api_key_env": "GROQ_API_KEY",
        },
        True,
        "Create a free key at console.groq.com. It is saved only on this computer.",
    ),
    "gemini": Preset(
        "Google Gemini (free key)",
        {
            "provider": "openai-compatible",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "model": "gemini-flash-latest",
            "api_key_env": "GEMINI_API_KEY",
        },
        True,
        "Create a free key at aistudio.google.com/apikey. It is saved only on this computer.",
    ),
    "ollama": Preset("Local model (Ollama)", {"provider": "ollama"}, False, ""),
}


def current_preset(cfg: LlmConfig) -> str | None:
    if cfg.provider == "ollama":
        return "ollama"
    for preset_id, preset in PRESETS.items():
        if preset.values.get("base_url") == cfg.base_url:
            return preset_id
    return None


def preset_help(preset_id: str, cfg: LlmConfig) -> str:
    if preset_id == "ollama":
        return OLLAMA_HELP.format(model=cfg.ollama_model)
    return PRESETS[preset_id].help


def apply_preset(cfg: LlmConfig, preset_id: str) -> LlmConfig:
    return dataclasses.replace(cfg, **PRESETS[preset_id].values)


def needs_key(cfg: LlmConfig) -> bool:
    return cfg.provider != "ollama" and bool(cfg.api_key_env)


def write_config(path: Path, values: dict[str, str]) -> None:
    lines = Path(path).read_text().splitlines(keepends=True)
    inside = False
    remaining = dict(values)
    for index, line in enumerate(lines):
        header = re.match(r"\s*\[(.+?)\]\s*$", line)
        if header:
            inside = header.group(1) == "llm"
            continue
        if not inside:
            continue
        key = re.match(r"(\w+)\s*=", line)
        if key and key.group(1) in remaining:
            lines[index] = f"{key.group(1)} = {json.dumps(remaining.pop(key.group(1)))}\n"
    Path(path).write_text("".join(lines))


def verify(cfg: LlmConfig, key: str, make_client=None) -> str | None:
    import openai

    if cfg.provider == "ollama":
        base_url, model, key, name = cfg.ollama_base_url, cfg.ollama_model, "not-needed", "Ollama"
    else:
        preset_id = current_preset(cfg)
        base_url, model = cfg.base_url, cfg.model
        name = PRESETS[preset_id].name.split(" (")[0] if preset_id else "the provider"
    make_client = make_client or openai.OpenAI
    client = make_client(base_url=base_url, api_key=key, timeout=CHECK_TIMEOUT_S, max_retries=0)
    try:
        client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=16
        )
    except openai.APIConnectionError:
        if cfg.provider == "ollama":
            return "Could not reach Ollama. Start it and check that the model is installed."
        return f"Could not reach {name}. Check your internet connection."
    except (openai.AuthenticationError, openai.PermissionDeniedError):
        return f"{name} rejected that key. Check that you copied all of it."
    except openai.NotFoundError:
        return f"{name} does not have the model {model}."
    except openai.RateLimitError:
        return None
    except openai.APIStatusError as error:
        return f"{name} returned an error ({error.status_code})."
    return None
