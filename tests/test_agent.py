import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from voice.agent import VoiceAgent
from voice.errors import ConfigError, InputExhausted
from voice.stages.llm import LlmConfigError
from voice.audio.segmenter import UtteranceEnd
from voice.stages.tts import SpeechChunk, TtsConfigError

UTTERANCE = UtteranceEnd(
    audio=np.zeros(1600, dtype="float32"), speech_ms=1000, silence_ms=704, decision_s=0.0005
)


class FakeSTT:
    def __init__(self, texts):
        self.texts = list(texts)
        self.audio_seen = []

    def transcribe(self, audio, sample_rate):
        self.audio_seen.append(audio)
        return SimpleNamespace(text=self.texts.pop(0), elapsed_s=0.2)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def stream(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        middle = len(reply) // 2
        yield reply[:middle]
        yield reply[middle:]


class FakeTTS:
    def __init__(self):
        self.spoken = []

    def synthesize(self, text):
        self.spoken.append(text)
        return SpeechChunk(np.ones(10, dtype="float32"), 22050)


def make_agent(texts, replies, listens=None):
    items = iter(listens if listens is not None else [UTTERANCE] * len(texts))
    played = []

    def listen():
        item = next(items)
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item
        return item

    llm = FakeLLM(replies)
    tts = FakeTTS()
    stt = FakeSTT(texts)
    agent = VoiceAgent(
        listen=listen,
        stt=stt,
        llm=llm,
        tts=tts,
        play=lambda samples, rate: played.append((len(samples), rate)),
        sample_rate=16000,
    )
    agent.stt = stt
    return agent, llm, tts, played


def test_turn_runs_stt_llm_tts_and_plays_the_reply():
    agent, llm, tts, played = make_agent(["Yesterday I go"], ["Oh, you went? Where?"])
    result = agent.run_turn()

    assert result.user_text == "Yesterday I go"
    assert result.reply_text == "Oh, you went? Where?"
    assert tts.spoken == ["Oh, you went?", "Where?"]
    assert played == [(10, 22050), (10, 22050)]
    assert result.sentences == 2


def test_stt_receives_the_utterance_audio():
    agent, _, _, _ = make_agent(["hi"], ["hello"])
    agent.run_turn()
    assert agent.stt.audio_seen[0] is UTTERANCE.audio


def test_turn_reports_timings():
    agent, _, _, _ = make_agent(["hi"], ["hello"])
    result = agent.run_turn()
    assert result.turn_wait_ms == 704
    assert result.turn_decision_s == 0.0005
    assert result.stt_s == 0.2
    assert result.llm_first_token_s is not None
    assert result.llm_total_s >= result.llm_first_token_s
    assert result.tts_s >= 0
    assert result.first_audio_s is not None
    assert result.first_audio_s >= 0


def test_timing_line_is_logged(caplog):
    import logging

    caplog.set_level(logging.INFO)
    agent, _, _, _ = make_agent(["hi"], ["hello"])
    agent.run_turn()
    assert "turn end after 704 ms of silence" in caplog.text
    assert "first audio" in caplog.text


def test_history_is_recorded_after_a_turn():
    agent, _, _, _ = make_agent(["hi"], ["hello"])
    agent.run_turn()
    assert agent.conversation.messages == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_second_turn_sends_the_earlier_exchange_to_the_llm():
    agent, llm, _, _ = make_agent(["hi", "I am fine"], ["hello", "good"])
    agent.run_turn()
    agent.run_turn()
    assert llm.seen[1] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "I am fine"},
    ]


def test_blank_transcript_is_ignored_without_calling_the_llm():
    agent, llm, tts, played = make_agent(["   "], [])
    assert agent.run_turn() is None
    assert llm.seen == []
    assert played == []
    assert agent.conversation.messages == []


def test_exhausted_input_propagates_from_a_single_turn():
    agent, _, _, _ = make_agent([], [], listens=[InputExhausted])
    with pytest.raises(InputExhausted):
        agent.run_turn()


def test_empty_reply_is_not_spoken():
    agent, _, tts, played = make_agent(["hi"], [""])
    assert agent.run_turn() is None
    assert tts.spoken == []
    assert played == []


def test_failed_llm_call_leaves_history_unchanged():
    agent, _, _, played = make_agent(["hi"], [RuntimeError("network down")])
    with pytest.raises(RuntimeError):
        agent.run_turn()
    assert agent.conversation.messages == []
    assert played == []


def test_run_survives_a_failed_turn_and_continues():
    agent, _, _, played = make_agent(
        ["hi", "again"],
        [RuntimeError("network down"), "hello"],
        listens=[UTTERANCE, UTTERANCE, KeyboardInterrupt],
    )
    seen = []
    agent.run(on_turn=seen.append)
    assert [r.reply_text for r in seen] == ["hello"]
    assert len(played) == 1


def test_run_ends_cleanly_when_input_is_exhausted():
    agent, _, _, _ = make_agent(["hi"], ["hello"], listens=[UTTERANCE, InputExhausted])
    seen = []
    agent.run(on_turn=seen.append)
    assert [r.reply_text for r in seen] == ["hello"]


def test_run_stops_on_ctrl_c():
    def interrupt():
        raise KeyboardInterrupt

    agent = VoiceAgent(interrupt, None, None, None, None, 16000)
    agent.run()


@pytest.mark.parametrize(
    "error", [LlmConfigError("no key"), TtsConfigError("no voice"), ConfigError("bad")]
)
def test_run_does_not_swallow_config_errors(error):
    agent, _, _, _ = make_agent(["hi"], [error])
    with pytest.raises(type(error)):
        agent.run()


def make_interruptible_agent(watch, replies=("First part here. Second part here.",)):
    stopped = threading.Event()
    playing = threading.Event()
    played = []

    def play(samples, rate):
        playing.set()
        played.append(len(samples))
        stopped.wait(2)

    agent = VoiceAgent(
        listen=lambda: UTTERANCE,
        stt=FakeSTT(["hello there"] * 3),
        llm=FakeLLM(list(replies)),
        tts=FakeTTS(),
        play=play,
        sample_rate=16000,
        watch=lambda done: watch(done, playing),
        stop_playback=stopped.set,
    )
    return agent, played


def test_an_interruption_cuts_the_reply_and_keeps_only_whole_sentences_heard():
    first_done = threading.Event()
    calls = []
    release = threading.Event()

    def play(samples, rate):
        calls.append(1)
        if len(calls) == 1:
            first_done.set()
            return
        release.wait(2)

    def watch(done, playing):
        first_done.wait(2)
        time.sleep(0.1)
        return True

    agent = VoiceAgent(
        listen=lambda: UTTERANCE,
        stt=FakeSTT(["hello there"]),
        llm=FakeLLM(["First part here. Second part here."]),
        tts=FakeTTS(),
        play=play,
        sample_rate=16000,
        watch=lambda done: watch(done, None),
        stop_playback=release.set,
    )
    result = agent.run_turn()

    assert result.interrupted
    assert result.reply_text == "First part here."
    assert agent.conversation.messages == [
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "First part here."},
    ]


def test_an_interruption_before_anything_is_heard_saves_no_assistant_message():
    def watch(done, playing):
        return True

    agent, _ = make_interruptible_agent(watch)
    result = agent.run_turn()
    assert result.interrupted
    assert result.reply_text == ""
    assert [m["role"] for m in agent.conversation.messages] == ["user"]


def test_no_interruption_speaks_the_whole_reply():
    def watch(done, playing):
        done.wait(5)
        return False

    agent, played = make_interruptible_agent(watch)
    agent._stop_playback = lambda: None
    agent._play = lambda samples, rate: played.append(len(samples))
    result = agent.run_turn()
    assert not result.interrupted
    assert result.reply_text == "First part here. Second part here."
    assert len(played) == 2


def test_an_error_from_the_watcher_stops_the_reply_and_is_raised():
    def watch(done, playing):
        playing.wait(2)
        raise RuntimeError("mic died")

    agent, _ = make_interruptible_agent(watch)
    with pytest.raises(RuntimeError, match="mic died"):
        agent.run_turn()


def test_an_error_while_speaking_is_raised_from_the_turn():
    def watch(done, playing):
        done.wait(5)
        return False

    agent, _ = make_interruptible_agent(watch, replies=[RuntimeError("llm down")])
    with pytest.raises(RuntimeError, match="llm down"):
        agent.run_turn()


def test_an_unanswered_turn_is_merged_into_the_next_user_message():
    agent, llm, _, _ = make_agent(["first thing", "second thing"], ["", "Sure, tell me more."])
    agent.run_turn()
    agent.run_turn()
    assert llm.seen[1] == [{"role": "user", "content": "first thing second thing"}]
    roles = [m["role"] for m in agent.conversation.messages]
    assert all(a != b for a, b in zip(roles, roles[1:]))
