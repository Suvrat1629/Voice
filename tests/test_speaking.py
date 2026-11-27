import logging
import threading
import time

import numpy as np
import pytest

from voice.speaking import SequentialPlayer, speak_stream, split_sentences
from voice.stages.tts import SpeechChunk


def sentences(*deltas, **kwargs):
    return list(split_sentences(deltas, **kwargs))


def test_splits_on_sentence_endings():
    assert sentences("Hello there. How are you?") == ["Hello there.", "How are you?"]


def test_streaming_character_by_character_gives_the_same_result():
    text = "Hello there. How are you? I am fine!"
    assert list(split_sentences(list(text))) == ["Hello there.", "How are you?", "I am fine!"]


def test_handles_question_and_exclamation_marks():
    assert sentences("Really? Absolutely! Of course.") == ["Really?", "Absolutely!", "Of course."]


def test_abbreviations_do_not_end_a_sentence():
    assert sentences("Dr. Smith is here today. Are you ready?") == [
        "Dr. Smith is here today.",
        "Are you ready?",
    ]


def test_initials_do_not_end_a_sentence():
    assert sentences("J. K. Rowling wrote it. Right?") == ["J. K. Rowling wrote it.", "Right?"]


def test_decimals_do_not_end_a_sentence():
    assert sentences("It costs 3.5 dollars today. Okay?") == ["It costs 3.5 dollars today.", "Okay?"]


def test_closing_quotes_stay_with_their_sentence():
    assert sentences('He said "Go home." Then he left.') == ['He said "Go home."', "Then he left."]


def test_ellipsis_ends_a_sentence():
    assert sentences("Well... I think so. Maybe?") == ["Well...", "I think so.", "Maybe?"]


def test_very_short_fragments_are_merged_with_the_next_sentence():
    assert sentences("Oh. You went there?") == ["Oh. You went there?"]
    assert sentences("Hi! How are you?") == ["Hi! How are you?"]


def test_min_chars_can_be_turned_off():
    assert sentences("Hi! How are you?", min_chars=0) == ["Hi!", "How are you?"]


def test_text_without_a_final_terminator_is_flushed():
    assert sentences("Hello there. How are") == ["Hello there.", "How are"]


def test_a_final_sentence_without_trailing_space_is_flushed():
    assert sentences("Hello there. ", "How are you?") == ["Hello there.", "How are you?"]


def test_no_terminator_at_all_is_one_sentence():
    assert sentences("just some words") == ["just some words"]


def test_empty_and_blank_input_give_nothing():
    assert sentences() == []
    assert sentences("", "  ", "\n") == []


def test_newlines_separate_sentences_like_spaces():
    assert sentences("First sentence.\n\nSecond sentence.") == ["First sentence.", "Second sentence."]


def test_first_sentence_is_yielded_before_the_stream_is_finished():
    consumed = []

    def deltas():
        for piece in ["Hello there. ", "How are ", "you today?"]:
            consumed.append(piece)
            yield piece

    first = next(split_sentences(deltas()))
    assert first == "Hello there."
    assert consumed == ["Hello there. ", "How are "] or consumed == ["Hello there. "]


def play_recorder():
    calls = []

    def play(samples, rate):
        calls.append((len(samples), rate))

    return play, calls


def test_player_plays_in_order_with_each_rate():
    play, calls = play_recorder()
    player = SequentialPlayer(play)
    player.start()
    player.submit(np.zeros(3), 22050)
    player.submit(np.zeros(5), 24000)
    player.finish()
    assert calls == [(3, 22050), (5, 24000)]


def test_player_records_when_audio_first_started():
    play, _ = play_recorder()
    player = SequentialPlayer(play)
    assert player.first_audio_at is None
    player.start()
    before = time.perf_counter()
    player.submit(np.zeros(3), 22050)
    player.finish()
    assert player.first_audio_at >= before


def test_player_with_nothing_submitted_has_no_first_audio():
    player = SequentialPlayer(lambda s, r: None)
    player.start()
    player.finish()
    assert player.first_audio_at is None


def test_player_finish_waits_for_slow_playback():
    done = []

    def slow(samples, rate):
        time.sleep(0.05)
        done.append(1)

    player = SequentialPlayer(slow)
    player.start()
    for _ in range(3):
        player.submit(np.zeros(1), 1)
    player.finish()
    assert len(done) == 3


def test_player_reraises_playback_errors_and_skips_the_rest():
    played = []

    def broken(samples, rate):
        played.append(len(samples))
        raise RuntimeError("no sound card")

    player = SequentialPlayer(broken)
    player.start()
    player.submit(np.zeros(1), 1)
    player.submit(np.zeros(2), 1)
    with pytest.raises(RuntimeError, match="no sound card"):
        player.finish()
    assert played == [1]


def test_player_abort_drops_queued_audio():
    release = threading.Event()
    played = []

    def blocking(samples, rate):
        release.wait(5)
        played.append(len(samples))

    player = SequentialPlayer(blocking)
    player.start()
    player.submit(np.zeros(1), 1)
    player.submit(np.zeros(2), 1)
    player.submit(np.zeros(3), 1)
    time.sleep(0.05)
    threading.Timer(0.1, release.set).start()
    player.abort()
    assert played == [1]


class FakeLLM:
    def __init__(self, deltas, error=None, before=None):
        self.deltas = deltas
        self.error = error
        self.before = before
        self.messages_seen = None

    def stream(self, messages):
        self.messages_seen = messages
        for index, delta in enumerate(self.deltas):
            if self.before is not None:
                self.before(index)
            yield delta
        if self.error is not None:
            raise self.error


class FakeTTS:
    def __init__(self, on_synthesize=None, none_for=()):
        self.texts = []
        self.on_synthesize = on_synthesize
        self.none_for = none_for

    def synthesize(self, text):
        self.texts.append(text)
        if self.on_synthesize is not None:
            self.on_synthesize(text)
        if text in self.none_for:
            return None
        return SpeechChunk(np.ones(len(text), dtype="float32"), 22050)


def test_each_sentence_is_synthesised_and_played_in_order():
    play, calls = play_recorder()
    llm = FakeLLM(["Hello there. ", "How are you?"])
    tts = FakeTTS()

    reply = speak_stream(llm, tts, play, [{"role": "user", "content": "hi"}])

    assert tts.texts == ["Hello there.", "How are you?"]
    assert calls == [(len("Hello there."), 22050), (len("How are you?"), 22050)]
    assert reply.text == "Hello there. How are you?"
    assert reply.sentences == 2
    assert llm.messages_seen == [{"role": "user", "content": "hi"}]


def test_speech_starts_before_the_llm_has_finished():
    first_audio_started = threading.Event()
    saw_audio_before_rest = []

    def before(index):
        if index == 1:
            saw_audio_before_rest.append(first_audio_started.wait(5))

    def play(samples, rate):
        first_audio_started.set()

    llm = FakeLLM(["Hello there. ", "How are you?"], before=before)
    speak_stream(llm, FakeTTS(), play, [])

    assert saw_audio_before_rest == [True]


def test_the_next_sentence_is_synthesised_while_the_previous_one_plays():
    second_started = threading.Event()
    overlapped = []

    def on_synthesize(text):
        if text == "How are you?":
            second_started.set()

    played = []

    def play(samples, rate):
        if not played:
            overlapped.append(second_started.wait(5))
        played.append(len(samples))

    speak_stream(FakeLLM(["Hello there. ", "How are you?"]), FakeTTS(on_synthesize), play, [])

    assert overlapped == [True]
    assert len(played) == 2


def test_timings_are_reported():
    reply = speak_stream(FakeLLM(["Hello there."]), FakeTTS(), lambda s, r: None, [])
    assert reply.first_token_s is not None
    assert reply.llm_total_s >= reply.first_token_s
    assert reply.tts_s >= 0
    assert reply.first_audio_at is not None


def test_an_empty_reply_plays_nothing():
    play, calls = play_recorder()
    reply = speak_stream(FakeLLM([]), FakeTTS(), play, [])
    assert reply.text == ""
    assert reply.sentences == 0
    assert reply.first_token_s is None
    assert reply.first_audio_at is None
    assert calls == []


def test_sentences_with_no_audio_are_skipped():
    play, calls = play_recorder()
    tts = FakeTTS(none_for=("Skip this one.",))
    reply = speak_stream(FakeLLM(["Skip this one. ", "Say this one."]), tts, play, [])
    assert len(calls) == 1
    assert reply.sentences == 1
    assert reply.text == "Skip this one. Say this one."


def test_an_llm_error_after_some_speech_is_raised_once_playback_ends():
    play, calls = play_recorder()
    llm = FakeLLM(["Hello there. "], error=RuntimeError("connection lost"))
    with pytest.raises(RuntimeError, match="connection lost"):
        speak_stream(llm, FakeTTS(), play, [])
    assert len(calls) == 1


def test_an_llm_error_before_any_text_is_raised():
    play, calls = play_recorder()
    with pytest.raises(RuntimeError, match="bad key"):
        speak_stream(FakeLLM([], error=RuntimeError("bad key")), FakeTTS(), play, [])
    assert calls == []


def test_a_tts_error_is_raised_and_the_llm_is_told_to_stop():
    yielded = []

    def before(index):
        yielded.append(index)
        time.sleep(0.002)

    deltas = [f"Sentence number {i}. " for i in range(2000)]
    count = []

    def explode(text):
        count.append(text)
        if len(count) == 2:
            raise RuntimeError("tts crashed")

    with pytest.raises(RuntimeError, match="tts crashed"):
        speak_stream(FakeLLM(deltas, before=before), FakeTTS(explode), lambda s, r: None, [])

    time.sleep(0.1)
    settled = len(yielded)
    time.sleep(0.2)
    assert len(yielded) == settled
    assert settled < 2000


def test_a_playback_error_is_raised():
    def broken(samples, rate):
        raise RuntimeError("no sound card")

    with pytest.raises(RuntimeError, match="no sound card"):
        speak_stream(FakeLLM(["Hello there."]), FakeTTS(), broken, [])


def test_the_reply_is_logged(caplog):
    caplog.set_level(logging.INFO)
    speak_stream(FakeLLM(["Hello there."]), FakeTTS(), lambda s, r: None, [])
    assert "Hello there." in caplog.text


def test_cancel_stops_playback_and_reports_what_was_heard():
    playing = threading.Event()
    stop_called = threading.Event()
    cancel = threading.Event()

    def play(samples, rate):
        playing.set()
        stop_called.wait(5)

    def stop():
        stop_called.set()

    def canceller():
        playing.wait(5)
        time.sleep(0.05)
        cancel.set()

    threading.Thread(target=canceller, daemon=True).start()
    llm = FakeLLM(["First sentence here. ", "Second sentence here."])
    reply = speak_stream(llm, FakeTTS(), play, [], cancel=cancel, stop_playback=stop)

    assert reply.interrupted
    assert stop_called.is_set()
    assert reply.heard_text == ""


def test_cancel_before_anything_is_played_hears_nothing():
    cancel = threading.Event()
    cancel.set()
    play, calls = play_recorder()
    reply = speak_stream(FakeLLM(["Hello there."]), FakeTTS(), play, [], cancel=cancel)
    assert reply.interrupted
    assert reply.heard_text == ""
    assert calls == []


def test_cancel_stops_the_llm_stream():
    cancel = threading.Event()
    yielded = []

    def before(index):
        yielded.append(index)
        if index == 3:
            cancel.set()
        time.sleep(0.005)

    deltas = [f"Sentence number {i}. " for i in range(1000)]
    speak_stream(FakeLLM(deltas, before=before), FakeTTS(), lambda s, r: time.sleep(0.01), [], cancel=cancel)
    time.sleep(0.1)
    settled = len(yielded)
    time.sleep(0.2)
    assert len(yielded) == settled < 1000


def test_player_heard_text_counts_only_sentences_that_finished_playing():
    release = threading.Event()
    first_done = threading.Event()
    calls = []

    def play(samples, rate):
        calls.append(1)
        if len(calls) == 1:
            return
        first_done.set()
        release.wait(5)

    player = SequentialPlayer(play, stop=release.set)
    player.start()
    player.submit(np.zeros(100), 100, "One two three four.")
    player.submit(np.zeros(100), 100, "Five six seven eight.")
    first_done.wait(5)
    time.sleep(0.2)
    player.interrupt()
    assert player.heard_text() == "One two three four."


def test_nothing_is_heard_when_the_first_sentence_is_cut():
    started = threading.Event()
    release = threading.Event()

    def play(samples, rate):
        started.set()
        release.wait(5)

    player = SequentialPlayer(play, stop=release.set)
    player.start()
    player.submit(np.zeros(100), 100, "One two three four.")
    started.wait(5)
    player.interrupt()
    assert player.heard_text() == ""


def test_a_normal_reply_has_heard_text_equal_to_text():
    reply = speak_stream(FakeLLM(["Hello there."]), FakeTTS(), lambda s, r: None, [])
    assert not reply.interrupted
    assert reply.heard_text == reply.text
