from types import SimpleNamespace

import numpy as np

from voice.audio.wavio import read_wav
from voice.cli import chat


def test_save_utterances_writes_each_utterance_and_returns_it(tmp_path):
    utterance = SimpleNamespace(audio=np.full(1600, 0.25, dtype="float32"))
    listen = chat.save_utterances(lambda: utterance, str(tmp_path / "out"), 16000)

    assert listen() is utterance
    assert listen() is utterance

    files = sorted((tmp_path / "out").glob("*.wav"))
    assert len(files) == 2
    samples, rate = read_wav(files[0])
    assert rate == 16000
    assert len(samples) == 1600


def test_show_turn_marks_interrupted_replies(capsys):
    result = SimpleNamespace(user_text="hi", reply_text="Hello there.", interrupted=True)
    chat.show_turn(result)
    out = capsys.readouterr().out
    assert "You: hi" in out
    assert "Bot: Hello there. [interrupted]" in out


def test_show_turn_has_no_marker_for_complete_replies(capsys):
    result = SimpleNamespace(user_text="hi", reply_text="Hello there.", interrupted=False)
    chat.show_turn(result)
    assert "[interrupted]" not in capsys.readouterr().out


def test_show_feedback_reviews_only_the_learners_sentences(capsys):
    from voice.config import LlmConfig
    from voice.stages.llm import Conversation

    conversation = Conversation()
    conversation.add_user("I go yesterday")
    conversation.add_assistant("Oh, you went? Where?")
    seen = []

    class Fake:
        def stream(self, messages):
            seen.append(messages)
            yield '[{"category": "past tense", "wrong": "I go", "right": "I went"}]'

    chat.show_feedback(conversation, LlmConfig(), create=lambda cfg: Fake())
    out = capsys.readouterr().out
    assert "Session feedback" in out
    assert "Past tense x1" in out
    assert seen[0] == [{"role": "user", "content": "1. I go yesterday"}]


def test_show_feedback_prints_nothing_for_an_empty_session(capsys):
    from voice.config import LlmConfig
    from voice.stages.llm import Conversation

    chat.show_feedback(Conversation(), LlmConfig(), create=lambda cfg: None)
    assert capsys.readouterr().out == ""


def test_show_turn_prints_the_timing_detail_when_given(capsys):
    result = SimpleNamespace(user_text="hi", reply_text="Hello.", interrupted=False)
    chat.show_turn(result, "(waited 0.2 s)")
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == ["You: hi", "Bot: Hello.", "(waited 0.2 s)"]
