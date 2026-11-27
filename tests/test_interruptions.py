import logging
from types import SimpleNamespace

import numpy as np
import pytest

from voice.interruptions import is_reaction, make_interruption_check


@pytest.mark.parametrize(
    "text",
    ["Mm-hmm.", "Yeah", "uh-huh", "Oh, nice!", "Oh I see", "Right.", "Wow, that's cool", "Thank you.",
     "You", "okay okay", "", "   ", "...", "Got it", "Of course"],
)
def test_reactions_are_not_interruptions(text):
    assert is_reaction(text)


@pytest.mark.parametrize(
    "text",
    ["Wait, actually", "No", "No, I meant something else", "Let's talk about my family",
     "Yeah but I have a question", "Stop", "What?", "Can you repeat that"],
)
def test_real_speech_is_an_interruption(text):
    assert not is_reaction(text)


def test_a_long_run_of_reaction_words_is_still_an_interruption():
    assert not is_reaction("yeah yeah yeah yeah yeah")


def test_punctuation_and_case_do_not_matter():
    assert is_reaction("MM-HMM!!!")
    assert is_reaction("Yeah, yeah.")


def test_the_check_transcribes_the_audio_and_judges_it(caplog):
    caplog.set_level(logging.INFO)
    seen = []

    class FakeSTT:
        def __init__(self, text):
            self.text = text

        def transcribe(self, audio, sample_rate):
            seen.append((len(audio), sample_rate))
            return SimpleNamespace(text=self.text)

    audio = np.zeros(800, dtype="float32")
    assert make_interruption_check(FakeSTT("Mm-hmm."), 16000)(audio) is False
    assert make_interruption_check(FakeSTT("Wait, actually"), 16000)(audio) is True
    assert seen == [(800, 16000), (800, 16000)]
    assert "interruption" in caplog.text and "ignored" in caplog.text
