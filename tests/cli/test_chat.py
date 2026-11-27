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
