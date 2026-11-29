import numpy as np
import pytest

from voice.config import TurnConfig, VadConfig
from voice.audio.segmenter import BackchannelCue, SpeechStart, UtteranceEnd, UtteranceSegmenter
from voice.stages.turn import SilenceRule

CHUNK = 512
RATE = 16000
CHUNK_MS = 32


def make_segmenter(end_silence_ms=700, end_of_turn=None, backchannel=None, **vad_overrides):
    cfg = VadConfig(**{**VadConfig().__dict__, **vad_overrides})
    rule = end_of_turn or SilenceRule(TurnConfig(end_silence_ms=end_silence_ms))
    return UtteranceSegmenter(cfg, CHUNK, RATE, rule, backchannel)


def chunk(value=0.0):
    return np.full(CHUNK, value, dtype="float32")


def run(segmenter, probabilities, values=None):
    events = []
    for i, p in enumerate(probabilities):
        value = values[i] if values is not None else p
        events.extend(segmenter.feed(chunk(value), p))
    return events


def test_silence_produces_no_events():
    assert run(make_segmenter(), [0.0] * 100) == []


def test_blip_shorter_than_min_speech_is_ignored():
    assert run(make_segmenter(), [0.0] * 5 + [0.9, 0.9] + [0.0] * 50) == []


def test_speech_start_fires_after_min_speech_chunks():
    segmenter = make_segmenter()
    events = run(segmenter, [0.9, 0.9])
    assert events == []
    events = run(segmenter, [0.9])
    assert events == [SpeechStart()]
    assert segmenter.in_speech


def test_utterance_ends_after_end_silence():
    segmenter = make_segmenter()
    events = run(segmenter, [0.9] * 10 + [0.0] * 21)
    assert [type(e) for e in events] == [SpeechStart]
    events = run(segmenter, [0.0])
    assert [type(e) for e in events] == [UtteranceEnd]
    assert not segmenter.in_speech


def test_short_pause_does_not_split_utterance():
    probabilities = [0.9] * 5 + [0.0] * 10 + [0.9] * 5 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    ends = [e for e in events if isinstance(e, UtteranceEnd)]
    starts = [e for e in events if isinstance(e, SpeechStart)]
    assert len(starts) == 1
    assert len(ends) == 1


def test_audio_includes_pre_roll_speech_and_trailing_silence():
    probabilities = [0.0] * 10 + [0.9] * 10 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    end = events[-1]
    assert isinstance(end, UtteranceEnd)
    assert len(end.audio) == (6 + 10 + 22) * CHUNK


def test_pre_roll_is_capped():
    probabilities = [0.0] * 100 + [0.9] * 3 + [0.0] * 22
    end = run(make_segmenter(), probabilities)[-1]
    assert len(end.audio) == (6 + 3 + 22) * CHUNK


def test_pre_roll_keeps_the_chunks_just_before_speech():
    values = [0.1] * 20 + [0.2] * 3 + [0.3] * 3 + [0.0] * 22
    probabilities = [0.0] * 20 + [0.9] * 3 + [0.9] * 3 + [0.0] * 22
    end = run(make_segmenter(), probabilities, values)[-1]
    assert end.audio[0] == pytest.approx(0.1)
    assert end.audio[6 * CHUNK] == pytest.approx(0.2)


def test_speech_ms_excludes_trailing_silence():
    probabilities = [0.9] * 10 + [0.0] * 22
    end = run(make_segmenter(), probabilities)[-1]
    assert end.speech_ms == pytest.approx(10 * CHUNK_MS)


def test_mid_probability_does_not_start_speech():
    assert run(make_segmenter(), [0.4] * 50) == []


def test_mid_probability_keeps_speech_going():
    probabilities = [0.9] * 5 + [0.4] * 40 + [0.0] * 22
    events = run(make_segmenter(), probabilities)
    end = [e for e in events if isinstance(e, UtteranceEnd)][0]
    assert len(end.audio) >= (5 + 40) * CHUNK


def test_second_utterance_after_first():
    one = [0.9] * 5 + [0.0] * 22
    events = run(make_segmenter(), one + [0.0] * 5 + one)
    assert [type(e) for e in events] == [SpeechStart, UtteranceEnd] * 2


def test_second_utterance_does_not_contain_first():
    segmenter = make_segmenter()
    run(segmenter, [0.9] * 5 + [0.0] * 22, values=[0.7] * 5 + [0.0] * 22)
    events = run(segmenter, [0.9] * 5 + [0.0] * 22, values=[0.5] * 5 + [0.0] * 22)
    end = events[-1]
    assert not np.any(np.isclose(end.audio, 0.7))


def test_custom_end_silence_changes_when_utterance_ends():
    segmenter = make_segmenter(end_silence_ms=320)
    events = run(segmenter, [0.9] * 5 + [0.0] * 10)
    assert isinstance(events[-1], UtteranceEnd)


def test_utterance_end_reports_how_long_it_waited():
    end = run(make_segmenter(), [0.9] * 10 + [0.0] * 22)[-1]
    assert end.silence_ms == pytest.approx(22 * CHUNK_MS)


def test_utterance_end_reports_decision_time():
    end = run(make_segmenter(), [0.9] * 10 + [0.0] * 22)[-1]
    assert end.decision_s >= 0.0


class RecordingRule:
    def __init__(self, over_after_ms):
        self.over_after_ms = over_after_ms
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def is_turn_over(self, audio, silence_ms):
        self.calls.append((len(audio), silence_ms))
        return silence_ms >= self.over_after_ms


def test_end_of_turn_rule_decides_when_the_utterance_ends():
    rule = RecordingRule(over_after_ms=100)
    events = run(make_segmenter(end_of_turn=rule), [0.9] * 5 + [0.0] * 5)
    assert isinstance(events[-1], UtteranceEnd)
    assert events[-1].silence_ms == pytest.approx(4 * CHUNK_MS)


def test_end_of_turn_rule_receives_the_audio_so_far_and_silence_length():
    rule = RecordingRule(over_after_ms=10_000)
    run(make_segmenter(end_of_turn=rule), [0.9] * 5 + [0.0] * 3)
    assert [ms for _, ms in rule.calls] == [CHUNK_MS, 2 * CHUNK_MS, 3 * CHUNK_MS]
    assert rule.calls[0][0] == 6 * CHUNK


def test_end_of_turn_rule_is_not_asked_during_speech_or_idle():
    rule = RecordingRule(over_after_ms=10_000)
    run(make_segmenter(end_of_turn=rule), [0.0] * 5 + [0.9] * 5)
    assert rule.calls == []


def test_end_of_turn_rule_is_reset_after_each_utterance():
    rule = RecordingRule(over_after_ms=100)
    segmenter = make_segmenter(end_of_turn=rule)
    resets_before = rule.resets
    run(segmenter, [0.9] * 5 + [0.0] * 5)
    assert rule.resets == resets_before + 1


class CueOnSecondSilence:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def should_backchannel(self, audio, silence_ms):
        return silence_ms == 2 * CHUNK_MS


def test_backchannel_rule_can_emit_a_cue_during_a_pause():
    events = run(make_segmenter(backchannel=CueOnSecondSilence()), [0.9] * 5 + [0.0] * 4)
    cues = [e for e in events if isinstance(e, BackchannelCue)]
    assert len(cues) == 1
    assert cues[0].silence_ms == pytest.approx(2 * CHUNK_MS)


def test_backchannel_cue_does_not_end_the_utterance():
    events = run(make_segmenter(backchannel=CueOnSecondSilence()), [0.9] * 5 + [0.0] * 4)
    assert not any(isinstance(e, UtteranceEnd) for e in events)


def test_backchannel_rule_is_reset_after_each_utterance():
    rule = CueOnSecondSilence()
    segmenter = make_segmenter(backchannel=rule)
    before = rule.resets
    run(segmenter, [0.9] * 5 + [0.0] * 22)
    assert rule.resets == before + 1


def test_no_backchannel_rule_means_no_cues():
    events = run(make_segmenter(), [0.9] * 5 + [0.0] * 22)
    assert not any(isinstance(e, BackchannelCue) for e in events)


from voice.audio.segmenter import PauseCancelled, PauseDetected


def make_speculating_segmenter(speculate_after_ms=200):
    from voice.config import TurnConfig, VadConfig
    from voice.stages.turn import SilenceRule

    return UtteranceSegmenter(
        VadConfig(), 512, 16000, SilenceRule(TurnConfig(end_silence_ms=700)),
        speculate_after_ms=speculate_after_ms,
    )


def feed(segmenter, probabilities):
    events = []
    for p in probabilities:
        events.extend(segmenter.feed(np.full(512, p, dtype="float32"), p))
    return events


def test_a_pause_event_is_emitted_once_per_pause_after_the_threshold():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 12)
    pauses = [e for e in events if isinstance(e, PauseDetected)]
    assert len(pauses) == 1
    assert pauses[0].silence_ms >= 200
    assert len(pauses[0].audio) > 0


def test_no_pause_event_before_the_threshold():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 5)
    assert not any(isinstance(e, PauseDetected) for e in events)


def test_speech_after_a_pause_cancels_it_and_a_new_pause_can_follow():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 9 + [0.9] * 5 + [0.0] * 9)
    kinds = [type(e).__name__ for e in events if isinstance(e, (PauseDetected, PauseCancelled))]
    assert kinds == ["PauseDetected", "PauseCancelled", "PauseDetected"]


def test_the_turn_still_ends_after_a_pause_event():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 30)
    assert any(isinstance(e, UtteranceEnd) for e in events)
    assert any(isinstance(e, PauseDetected) for e in events)


def test_the_pause_audio_is_a_prefix_of_the_final_audio():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 30)
    pause = next(e for e in events if isinstance(e, PauseDetected))
    end = next(e for e in events if isinstance(e, UtteranceEnd))
    assert np.array_equal(end.audio[: len(pause.audio)], pause.audio)
    assert len(end.audio) > len(pause.audio)


def test_speculation_is_off_by_default():
    segmenter = make_speculating_segmenter(0)
    events = feed(segmenter, [0.9] * 10 + [0.0] * 30)
    assert not any(isinstance(e, (PauseDetected, PauseCancelled)) for e in events)


def test_speculation_state_resets_between_utterances():
    segmenter = make_speculating_segmenter(200)
    events = feed(segmenter, ([0.9] * 10 + [0.0] * 30) * 2)
    assert len([e for e in events if isinstance(e, PauseDetected)]) == 2
