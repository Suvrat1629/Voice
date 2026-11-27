import dataclasses
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass

from dotenv import load_dotenv

from voice.config import LlmConfig
from voice.errors import ConfigError
from voice.stages.providers import create_provider

logger = logging.getLogger(__name__)

NO_KEY_PLACEHOLDER = "not-needed"


class LlmConfigError(ConfigError):
    pass


@dataclass(frozen=True)
class LlmReply:
    text: str
    first_token_s: float | None
    total_s: float


class Conversation:
    def __init__(self) -> None:
        self._messages: list[dict[str, str]] = []

    @property
    def messages(self) -> list[dict[str, str]]:
        return [dict(m) for m in self._messages]

    def with_user(self, text: str) -> list[dict[str, str]]:
        messages = self.messages
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] = f"{messages[-1]['content']} {text}"
        else:
            messages.append({"role": "user", "content": text})
        return messages

    def add_user(self, text: str) -> None:
        self._messages = self.with_user(text)

    def add_assistant(self, text: str) -> None:
        self._messages.append({"role": "assistant", "content": text})


def _default_client(cfg: LlmConfig):
    from openai import OpenAI

    if not cfg.api_key_env:
        return OpenAI(base_url=cfg.base_url, api_key=NO_KEY_PLACEHOLDER)

    load_dotenv()
    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise LlmConfigError(
            f"Set {cfg.api_key_env} in your environment or in a .env file to use the LLM"
        )
    return OpenAI(base_url=cfg.base_url, api_key=api_key)


class OpenAICompatibleLLM:
    def __init__(self, cfg: LlmConfig, client_factory=_default_client) -> None:
        self._cfg = cfg
        self._client_factory = client_factory
        self._client = None

    def load(self) -> None:
        if self._client is None:
            self._client = self._client_factory(self._cfg)

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        self.load()

        full_messages = [{"role": "system", "content": self._cfg.system_prompt}, *messages]
        response = self._client.chat.completions.create(
            model=self._cfg.model,
            messages=full_messages,
            stream=True,
            max_tokens=self._cfg.max_tokens,
            temperature=self._cfg.temperature,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def reply(self, messages: list[dict[str, str]]) -> LlmReply:
        start = time.perf_counter()
        first_token_s = None
        parts = []
        for delta in self.stream(messages):
            if first_token_s is None:
                first_token_s = time.perf_counter() - start
            parts.append(delta)
        total_s = time.perf_counter() - start

        reply = LlmReply(text="".join(parts).strip(), first_token_s=first_token_s, total_s=total_s)
        logger.info(
            "LLM first token %s, total %.2f s: %r",
            "n/a" if first_token_s is None else f"{first_token_s:.2f} s",
            total_s,
            reply.text,
        )
        return reply


class OllamaLLM(OpenAICompatibleLLM):
    def __init__(self, cfg: LlmConfig, client_factory=_default_client) -> None:
        local = dataclasses.replace(
            cfg, base_url=cfg.ollama_base_url, model=cfg.ollama_model, api_key_env=""
        )
        super().__init__(local, client_factory)


PROVIDERS = {"openai-compatible": OpenAICompatibleLLM, "ollama": OllamaLLM}


def create_llm(cfg: LlmConfig):
    return create_provider("LLM", cfg.provider, PROVIDERS, cfg, LlmConfigError)
