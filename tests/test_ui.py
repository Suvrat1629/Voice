import io
from types import SimpleNamespace

from voice.audio.segmenter import (
    BackchannelCue,
    PauseCancelled,
    PauseDetected,
    SpeechStart,
    UtteranceEnd,
)
from voice.ui import StatusLine, status_for, timing_line, timing_text

import numpy as np


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_status_is_drawn_in_place_on_a_terminal():
    out = Terminal()
    line = StatusLine(out)
    line.set("listening...")
    line.set("hearing you...")
    text = out.getvalue()
    assert text.count("\r\x1b[2K") == 2
    assert "listening..." in text and "hearing you..." in text


def test_status_is_silent_when_output_is_not_a_terminal():
    out = io.StringIO()
    line = StatusLine(out)
    line.set("listening...")
    line.clear()
    assert out.getvalue() == ""


def test_clear_only_writes_when_something_is_shown():
    out = Terminal()
    line = StatusLine(out)
    line.clear()
    assert out.getvalue() == ""
    line.set("x")
    out.truncate(0)
    out.seek(0)
    line.clear()
    assert out.getvalue() == "\r\x1b[2K"
    line.clear()
    assert out.getvalue() == "\r\x1b[2K"


def test_events_map_to_short_status_texts():
    audio = np.zeros(10, dtype="float32")
    assert status_for(SpeechStart()) == "hearing you..."
    assert status_for(PauseCancelled()) == "hearing you..."
    assert status_for(PauseDetected(audio=audio, silence_ms=320)) == "pause 0.3 s..."
    assert status_for(BackchannelCue(silence_ms=320)) == "mm-hmm"
    assert status_for(UtteranceEnd(audio=audio, speech_ms=1000)) == "thinking..."
    assert status_for(object()) is None


def test_timing_line_shows_the_turn_decision_and_the_first_sound():
    result = SimpleNamespace(turn_wait_ms=224, first_audio_s=1.31)
    text = timing_line(result)
    assert "turn ended after 0.22 s of silence" in text
    assert "first sound 1.31 s later" in text


def test_timing_line_copes_with_a_turn_that_made_no_sound():
    text = timing_line(SimpleNamespace(turn_wait_ms=700, first_audio_s=None))
    assert "first sound" not in text


def test_timing_text_has_no_terminal_codes():
    text = timing_text(SimpleNamespace(turn_wait_ms=700, first_audio_s=1.3))
    assert text == "(turn ended after 0.70 s of silence, first sound 1.30 s later)"
    assert "\x1b" not in text
