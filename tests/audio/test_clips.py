import random
import threading
from types import SimpleNamespace

import numpy as np

from voice.audio.clips import BackchannelClips
from voice.stages.tts import SpeechChunk


class FakeTTS:
    def __init__(self, missing=()):
        self.missing = missing

    def synthesize(self, text):
        if text in self.missing:
            return None
        return SpeechChunk(np.ones(len(text), dtype="float32"), 24000)


class FakeSpeaker:
    def __init__(self, block=None, fail=False):
        self.played = []
        self.block = block
        self.fail = fail
        self.started = threading.Event()

    def play(self, samples, rate):
        self.played.append((len(samples), rate))
        self.started.set()
        if self.block is not None:
            self.block.wait(2)
        if self.fail:
            raise RuntimeError("no sound card")


def wait_for(clips):
    if clips._thread is not None:
        clips._thread.join(2)


def test_load_synthesises_every_phrase():
    clips = BackchannelClips(FakeTTS(), FakeSpeaker(), ["Mm-hmm.", "Yeah."])
    clips.load()
    assert [phrase for phrase, _ in clips._clips] == ["Mm-hmm.", "Yeah."]


def test_load_skips_phrases_without_audio():
    clips = BackchannelClips(FakeTTS(missing=("Yeah.",)), FakeSpeaker(), ["Mm-hmm.", "Yeah."])
    clips.load()
    assert [phrase for phrase, _ in clips._clips] == ["Mm-hmm."]


def test_play_plays_a_loaded_clip_on_the_speaker():
    speaker = FakeSpeaker()
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm."])
    clips.load()
    assert clips.play(SimpleNamespace(silence_ms=320)) is True
    wait_for(clips)
    assert speaker.played == [(len("Mm-hmm."), 24000)]


def test_play_without_clips_does_nothing():
    speaker = FakeSpeaker()
    clips = BackchannelClips(FakeTTS(missing=("Yeah.",)), speaker, ["Yeah."])
    clips.load()
    assert clips.play() is False
    assert speaker.played == []


def test_play_does_not_block_the_caller():
    release = threading.Event()
    speaker = FakeSpeaker(block=release)
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm."])
    clips.load()
    assert clips.play() is True
    assert speaker.started.wait(2)
    release.set()
    wait_for(clips)


def test_a_second_clip_is_skipped_while_one_is_playing():
    release = threading.Event()
    speaker = FakeSpeaker(block=release)
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm.", "Yeah."])
    clips.load()
    assert clips.play() is True
    speaker.started.wait(2)
    assert clips.play() is False
    release.set()
    wait_for(clips)
    assert len(speaker.played) == 1


def test_the_same_phrase_is_not_repeated_back_to_back():
    speaker = FakeSpeaker()
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm.", "Yeah.", "Right."], random.Random(1))
    clips.load()
    phrases = []
    for _ in range(30):
        clips.play()
        wait_for(clips)
        phrases.append(clips._last_phrase)
    assert all(a != b for a, b in zip(phrases, phrases[1:]))
    assert set(phrases) == {"Mm-hmm.", "Yeah.", "Right."}


def test_a_single_phrase_can_repeat():
    speaker = FakeSpeaker()
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm."])
    clips.load()
    clips.play()
    wait_for(clips)
    assert clips.play() is True
    wait_for(clips)
    assert len(speaker.played) == 2


def test_a_playback_error_is_logged_and_does_not_raise(caplog):
    speaker = FakeSpeaker(fail=True)
    clips = BackchannelClips(FakeTTS(), speaker, ["Mm-hmm."])
    clips.load()
    clips.play()
    wait_for(clips)
    assert "Backchannel playback failed" in caplog.text


def test_every_phrase_is_played_once_per_round_in_a_random_order():
    speaker = FakeSpeaker()
    phrases = ["Mm-hmm.", "Yeah.", "Right.", "I see."]
    clips = BackchannelClips(FakeTTS(), speaker, phrases, random.Random(3))
    clips.load()
    played = []
    for _ in range(12):
        clips.play()
        wait_for(clips)
        played.append(clips._last_phrase)
    for start in range(0, 12, 4):
        assert sorted(played[start : start + 4]) == sorted(phrases)
    assert played[:4] != played[4:8] or played[4:8] != played[8:12]


def test_different_seeds_give_different_orders():
    orders = set()
    for seed in range(8):
        clips = BackchannelClips(FakeTTS(), FakeSpeaker(), ["a.", "b.", "c.", "d."], random.Random(seed))
        clips.load()
        orders.add(tuple(clips._next_clip()[0] for _ in range(4)))
    assert len(orders) > 1


def test_reloading_starts_a_fresh_round():
    clips = BackchannelClips(FakeTTS(), FakeSpeaker(), ["a.", "b."], random.Random(1))
    clips.load()
    clips._next_clip()
    clips.load()
    assert len(clips._bag) == 0
