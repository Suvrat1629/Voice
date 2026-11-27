import logging
import os
from types import SimpleNamespace

import pytest

from voice.stages import llm
from voice.config import LlmConfig
from voice.stages.llm import Conversation, LlmConfigError, OpenAICompatibleLLM


def chunk(content):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])


class FakeClient:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.chunks)


def make_llm(chunks, cfg=None):
    client = FakeClient(chunks)
    created = []

    def factory(c):
        created.append(c)
        return client

    return OpenAICompatibleLLM(cfg or LlmConfig(), client_factory=factory), client, created


USER = [{"role": "user", "content": "Yesterday I go to market"}]


def test_stream_yields_text_deltas():
    model, _, _ = make_llm([chunk("Oh, "), chunk("you went?")])
    assert list(model.stream(USER)) == ["Oh, ", "you went?"]


def test_stream_skips_empty_and_missing_content():
    model, _, _ = make_llm([chunk(None), chunk(""), chunk("hi")])
    assert list(model.stream(USER)) == ["hi"]


def test_stream_skips_chunks_without_choices():
    usage_only = SimpleNamespace(choices=[])
    model, _, _ = make_llm([usage_only, chunk("hi")])
    assert list(model.stream(USER)) == ["hi"]


def test_system_prompt_is_sent_first_and_history_is_untouched():
    cfg = LlmConfig(system_prompt="Be brief.")
    model, client, _ = make_llm([chunk("hi")], cfg)
    history = list(USER)

    list(model.stream(history))

    sent = client.calls[0]["messages"]
    assert sent[0] == {"role": "system", "content": "Be brief."}
    assert sent[1:] == USER
    assert history == USER


def test_request_uses_configured_options():
    cfg = LlmConfig(model="m", max_tokens=50, temperature=0.2)
    model, client, _ = make_llm([chunk("hi")], cfg)
    list(model.stream(USER))
    call = client.calls[0]
    assert call["model"] == "m"
    assert call["max_tokens"] == 50
    assert call["temperature"] == 0.2
    assert call["stream"] is True


def test_client_is_created_once_and_lazily():
    model, _, created = make_llm([chunk("hi")])
    assert created == []
    list(model.stream(USER))
    list(model.stream(USER))
    assert len(created) == 1


def test_reply_joins_and_strips_text():
    model, _, _ = make_llm([chunk(" Oh, "), chunk("you went? ")])
    assert model.reply(USER).text == "Oh, you went?"


def test_reply_reports_timing():
    model, _, _ = make_llm([chunk("hi")])
    reply = model.reply(USER)
    assert reply.first_token_s is not None
    assert 0 <= reply.first_token_s <= reply.total_s


def test_empty_stream_has_no_first_token():
    model, _, _ = make_llm([])
    reply = model.reply(USER)
    assert reply.text == ""
    assert reply.first_token_s is None


def test_reply_is_logged(caplog):
    caplog.set_level(logging.INFO)
    model, _, _ = make_llm([chunk("hello there")])
    model.reply(USER)
    assert "hello there" in caplog.text


def test_missing_api_key_names_the_variable(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("MY_TEST_KEY", raising=False)
    cfg = LlmConfig(api_key_env="MY_TEST_KEY")
    with pytest.raises(LlmConfigError, match="MY_TEST_KEY"):
        llm._default_client(cfg)


def test_default_client_uses_key_and_base_url(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.setenv("MY_TEST_KEY", "secret")
    cfg = LlmConfig(api_key_env="MY_TEST_KEY", base_url="http://localhost:11434/v1")
    client = llm._default_client(cfg)
    assert client.api_key == "secret"
    assert str(client.base_url).startswith("http://localhost:11434/v1")


def test_conversation_keeps_order_and_roles():
    conversation = Conversation()
    conversation.add_user("hi")
    conversation.add_assistant("hello")
    assert conversation.messages == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_conversation_messages_is_a_copy():
    conversation = Conversation()
    conversation.add_user("hi")
    conversation.messages[0]["content"] = "changed"
    conversation.messages.append({"role": "user", "content": "x"})
    assert conversation.messages == [{"role": "user", "content": "hi"}]


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_real_api_replies():
    reply = OpenAICompatibleLLM(LlmConfig()).reply(USER)
    assert reply.text
    assert reply.first_token_s is not None


def test_load_creates_the_client_immediately():
    model, _, created = make_llm([chunk("hi")])
    model.load()
    assert len(created) == 1
    list(model.stream(USER))
    assert len(created) == 1


def test_load_fails_fast_when_the_key_is_missing(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("MY_TEST_KEY", raising=False)
    model = OpenAICompatibleLLM(LlmConfig(api_key_env="MY_TEST_KEY"))
    with pytest.raises(LlmConfigError):
        model.load()


def test_empty_api_key_env_means_no_key_is_needed():
    cfg = LlmConfig(api_key_env="", base_url="http://localhost:11434/v1")
    client = llm._default_client(cfg)
    assert client.api_key == llm.NO_KEY_PLACEHOLDER


def test_ollama_uses_its_own_url_and_model_and_needs_no_key():
    cfg = LlmConfig(
        provider="ollama",
        base_url="https://api.example.com/v1",
        model="cloud-model",
        api_key_env="SOME_KEY",
        ollama_base_url="http://localhost:11434/v1",
        ollama_model="qwen2.5:3b",
    )
    seen = []

    def factory(c):
        seen.append(c)
        return FakeClient([chunk("hi")])

    model = llm.OllamaLLM(cfg, client_factory=factory)
    assert model.reply(USER).text == "hi"

    assert seen[0].base_url == "http://localhost:11434/v1"
    assert seen[0].model == "qwen2.5:3b"
    assert seen[0].api_key_env == ""


def test_ollama_sends_the_local_model_name():
    cfg = LlmConfig(ollama_model="qwen2.5:3b", system_prompt="Be brief.")
    client = FakeClient([chunk("hi")])
    model = llm.OllamaLLM(cfg, client_factory=lambda c: client)
    list(model.stream(USER))
    assert client.calls[0]["model"] == "qwen2.5:3b"
    assert client.calls[0]["messages"][0]["content"] == "Be brief."


def test_factory_builds_the_configured_provider():
    assert type(llm.create_llm(LlmConfig(provider="openai-compatible"))) is OpenAICompatibleLLM
    assert type(llm.create_llm(LlmConfig(provider="ollama"))) is llm.OllamaLLM


def test_factory_rejects_unknown_provider():
    with pytest.raises(LlmConfigError, match="Unknown LLM provider 'bogus'"):
        llm.create_llm(LlmConfig(provider="bogus"))


def test_ollama_provider_does_not_need_the_groq_key(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    model = llm.create_llm(LlmConfig(provider="ollama"))
    model.load()


def test_consecutive_user_messages_are_merged_into_one():
    conversation = Conversation()
    conversation.add_user("first")
    conversation.add_user("second")
    assert conversation.messages == [{"role": "user", "content": "first second"}]


def test_a_user_message_after_an_assistant_message_stays_separate():
    conversation = Conversation()
    conversation.add_user("hi")
    conversation.add_assistant("hello")
    conversation.add_user("again")
    assert [m["role"] for m in conversation.messages] == ["user", "assistant", "user"]


def test_with_user_merges_without_changing_the_history():
    conversation = Conversation()
    conversation.add_user("first")
    assert conversation.with_user("second") == [{"role": "user", "content": "first second"}]
    assert conversation.messages == [{"role": "user", "content": "first"}]


def test_with_user_on_an_empty_conversation():
    assert Conversation().with_user("hi") == [{"role": "user", "content": "hi"}]
