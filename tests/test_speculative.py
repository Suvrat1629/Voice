import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice.audio.segmenter import PauseCancelled, PauseDetected
from voice.speculative import SpeculativeSTT
from voice.stages.stt import Transcript


class FakeSTT:
    def __init__(self, delay=0.0, text=None, fail_first=False):
        self.calls = []
        self.delay = delay
        self.text = text
        self.fail_first = fail_first
        self.loaded = False

    def load(self):
        self.loaded = True

    def transcribe(self, audio, sample_rate):
        self.calls.append(len(audio))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("model crashed")
        time.sleep(self.delay)
        text = self.text or f"heard {len(audio)} samples"
        return Transcript(text=text, audio_s=len(audio) / sample_rate, elapsed_s=self.delay)


def audio(n):
    return np.arange(n, dtype="float32") / 1000


def test_a_pause_transcript_is_used_when_the_turn_ends_without_new_speech():
    stt = FakeSTT(text="hello there")
    spec = SpeculativeSTT(stt, 16000)
    base = audio(1000)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    final = np.concatenate([base, np.zeros(500, dtype="float32")])
    result = spec.transcribe(final, 16000)
    assert result.text == "hello there"
    assert stt.calls == [1000]
    assert result.audio_s == pytest.approx(len(final) / 16000)


def test_the_reported_time_is_how_long_the_caller_actually_waited():
    stt = FakeSTT(delay=0.2)
    spec = SpeculativeSTT(stt, 16000)
    base = audio(800)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    time.sleep(0.3)
    result = spec.transcribe(base, 16000)
    assert result.elapsed_s < 0.1


def test_waits_for_a_transcript_that_is_still_running():
    stt = FakeSTT(delay=0.2)
    spec = SpeculativeSTT(stt, 16000)
    base = audio(800)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    result = spec.transcribe(base, 16000)
    assert result.text.startswith("heard 800")
    assert stt.calls == [800]
    assert result.elapsed_s > 0.05


def test_new_speech_after_the_pause_discards_the_early_transcript():
    stt = FakeSTT()
    spec = SpeculativeSTT(stt, 16000)
    base = audio(1000)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    time.sleep(0.05)
    spec.on_pause(PauseCancelled())
    longer = np.concatenate([base, audio(700)])
    result = spec.transcribe(longer, 16000)
    assert result.text == "heard 1700 samples"
    assert stt.calls == [1000, 1700]


def test_audio_that_does_not_start_with_the_early_audio_is_transcribed_afresh():
    stt = FakeSTT()
    spec = SpeculativeSTT(stt, 16000)
    spec.on_pause(PauseDetected(audio=audio(1000), silence_ms=300))
    other = audio(1200) + 5
    result = spec.transcribe(other, 16000)
    assert result.text == "heard 1200 samples"


def test_with_no_early_transcript_it_just_transcribes():
    stt = FakeSTT(text="plain")
    spec = SpeculativeSTT(stt, 16000)
    assert spec.transcribe(audio(500), 16000).text == "plain"
    assert stt.calls == [500]


def test_an_early_transcript_is_used_only_once():
    stt = FakeSTT()
    spec = SpeculativeSTT(stt, 16000)
    base = audio(900)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    spec.transcribe(base, 16000)
    spec.transcribe(base, 16000)
    assert stt.calls == [900, 900]


def test_a_failed_early_transcript_falls_back_to_a_normal_one():
    stt = FakeSTT(fail_first=True)
    spec = SpeculativeSTT(stt, 16000)
    base = audio(900)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    result = spec.transcribe(base, 16000)
    assert result.text == "heard 900 samples"
    assert stt.calls == [900, 900]


def test_a_newer_pause_replaces_an_older_one():
    stt = FakeSTT()
    spec = SpeculativeSTT(stt, 16000)
    first = audio(900)
    spec.on_pause(PauseDetected(audio=first, silence_ms=300))
    spec.on_pause(PauseCancelled())
    second = np.concatenate([first, audio(400)])
    spec.on_pause(PauseDetected(audio=second, silence_ms=300))
    result = spec.transcribe(second, 16000)
    assert result.text == "heard 1300 samples"


def test_load_is_passed_to_the_real_model():
    stt = FakeSTT()
    SpeculativeSTT(stt, 16000).load()
    assert stt.loaded


def test_concurrent_transcriptions_never_overlap():
    running = []
    overlaps = []

    class Probe(FakeSTT):
        def transcribe(self, audio, sample_rate):
            running.append(1)
            if len(running) > 1:
                overlaps.append(1)
            time.sleep(0.05)
            running.pop()
            return Transcript("x", 0, 0)

    spec = SpeculativeSTT(Probe(), 16000)
    base = audio(800)
    spec.on_pause(PauseDetected(audio=base, silence_ms=300))
    other = audio(900) + 3
    spec.transcribe(other, 16000)
    assert overlaps == []
