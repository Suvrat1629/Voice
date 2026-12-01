import httpx2 as httpx
import openai
import pytest

from voice.app import llm_settings
from voice.config import LlmConfig


def status_error(cls, code):
    request = httpx.Request("POST", "http://x")
    return cls("boom", response=httpx.Response(code, request=request), body=None)


class FakeClient:
    def __init__(self, error=None, **kwargs):
        self.kwargs = kwargs
        self.chat = type("Chat", (), {"completions": self})()
        self._error = error
        self.called_with = None

    def create(self, **kwargs):
        self.called_with = kwargs
        if self._error:
            raise self._error


def check(cfg, key, error=None):
    holder = {}

    def make(**kwargs):
        holder["client"] = FakeClient(error, **kwargs)
        return holder["client"]

    return llm_settings.verify(cfg, key, make_client=make), holder["client"]


def test_a_working_key_passes_and_the_real_model_is_called():
    result, client = check(LlmConfig(), "k")
    assert result is None
    assert client.kwargs["api_key"] == "k"
    assert client.kwargs["base_url"] == "https://api.groq.com/openai/v1"
    assert client.called_with["model"] == "qwen/qwen3.8-27b"
    assert client.called_with["max_tokens"] <= 16


@pytest.mark.parametrize(
    "error, expected",
    [
        (status_error(openai.AuthenticationError, 401), "Groq rejected that key"),
        (status_error(openai.PermissionDeniedError, 403), "Groq rejected that key"),
        (status_error(openai.NotFoundError, 404), "does not have the model"),
        (status_error(openai.InternalServerError, 500), "returned an error (500)"),
        (openai.APIConnectionError(request=httpx.Request("POST", "http://x")), "Check your internet connection"),
    ],
)
def test_each_failure_gets_a_plain_message(error, expected):
    result, _ = check(LlmConfig(), "k", error)
    assert expected in result


def test_a_rate_limit_means_the_key_is_fine():
    result, _ = check(LlmConfig(), "k", status_error(openai.RateLimitError, 429))
    assert result is None


def test_the_local_model_is_checked_on_the_ollama_address_without_a_key():
    cfg = LlmConfig(provider="ollama")
    result, client = check(cfg, "")
    assert result is None
    assert client.kwargs["base_url"] == cfg.ollama_base_url
    assert client.called_with["model"] == cfg.ollama_model


def test_a_stopped_ollama_gets_a_start_it_message():
    error = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    result, _ = check(LlmConfig(provider="ollama"), "", error)
    assert "Start it" in result


def test_the_current_provider_is_recognised_from_the_config():
    assert llm_settings.current_preset(LlmConfig()) == "groq"
    assert llm_settings.current_preset(LlmConfig(provider="ollama")) == "ollama"
    assert llm_settings.current_preset(LlmConfig(base_url="https://example.com/v1")) is None


def test_applying_a_preset_changes_only_the_provider_fields():
    cfg = LlmConfig(temperature=0.9)
    gemini = llm_settings.apply_preset(cfg, "gemini")
    assert gemini.api_key_env == "GEMINI_API_KEY" and gemini.temperature == 0.9
    assert llm_settings.apply_preset(cfg, "ollama").base_url == cfg.base_url


def test_a_config_rewrite_touches_only_the_llm_lines(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[audio]\nmodel = "keep"\n\n[llm]\nprovider = "openai-compatible"\nmodel = "old"\n'
        "system_prompt = '''long\ntext'''\n\n[tts]\nmodel = \"keep\"\n"
    )
    llm_settings.write_config(path, {"provider": "ollama", "model": "new"})
    text = path.read_text()
    assert 'provider = "ollama"' in text and 'model = "new"' in text
    assert text.count('model = "keep"') == 2
    assert "system_prompt = '''long\ntext'''" in text
