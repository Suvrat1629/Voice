import numpy as np
import pytest

from test_ami import BCK, INF, w, write_speaker
from voice.ami import load_meeting
from voice.ami_backchannel import (
    Cue,
    Real,
    describe,
    random_cues,
    real_backchannels,
    score,
    simulate_cues,
    where_it_falls,
)
from voice.config import BackchannelConfig

SR = 16000
CFG = BackchannelConfig(
    provider="pause", min_pause_ms=300, max_pause_ms=600, min_speech_ms=2500, min_gap_s=8.0, falling_ratio=0.5
)


def steady(seconds):
    return np.full(int(seconds * SR), 0.1, dtype="float32")


def test_a_cue_comes_after_enough_speech_when_the_pause_reaches_the_minimum():
    cues = simulate_cues(steady(10), [(0.0, 4.0), (4.5, 6.0)], CFG)
    assert cues[0].time == pytest.approx(4.0 + 0.32, abs=0.001)
    assert not cues[0].trailing


def test_no_cue_when_the_speech_so_far_is_too_short():
    assert simulate_cues(steady(10), [(0.0, 1.0), (1.5, 6.0)], CFG)[0].trailing


def test_a_pause_shorter_than_the_minimum_gives_no_cue_inside_the_utterance():
    cues = simulate_cues(steady(10), [(0.0, 4.0), (4.2, 6.0)], CFG)
    assert [c.trailing for c in cues] == [True]


def test_the_gap_between_cues_is_respected():
    regions = [(0.0, 4.0), (4.5, 8.0), (8.5, 12.0)]
    cues = simulate_cues(steady(20), regions, CFG)
    assert len([c for c in cues if not c.trailing]) == 1


def test_a_cue_in_the_last_pause_before_the_turn_ends_is_marked_trailing():
    cues = simulate_cues(steady(10), [(0.0, 4.0)], CFG)
    assert [c.trailing for c in cues] == [True]


def test_a_voice_that_is_fading_out_gets_no_cue():
    timeline = np.concatenate(
        [
            np.full(int(3.0 * SR), 0.2),
            np.full(int(0.3 * SR), 0.02),
            np.zeros(int(0.6 * SR)),
            np.full(int(2.1 * SR), 0.2),
            np.zeros(2 * SR),
        ]
    ).astype("float32")
    cues = simulate_cues(timeline, [(0.0, 3.3), (3.9, 6.0)], CFG)
    assert [c for c in cues if not c.trailing] == []


def test_real_backchannels_are_attached_to_the_speaker_they_follow(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("so", 0, 1), w("anyway", 1, 4)], [(INF, 0, 1)])
    write_speaker(tmp_path, "M1", "B", [w("mm", 2.0, 2.3)], [(BCK, 0, 0)])
    write_speaker(tmp_path, "M1", "C", [w("yeah", 30, 30.3)], [(BCK, 0, 0)])
    found = real_backchannels("M1", load_meeting(tmp_path, "M1"))
    assert [(r.listener, r.talker) for r in found] == [("B", "A"), ("C", None)]


def test_a_backchannel_just_after_a_talker_stopped_still_has_that_talker(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("so", 0, 1)], [(INF, 0, 0)])
    write_speaker(tmp_path, "M1", "B", [w("mm", 1.8, 2.1)], [(BCK, 0, 0)])
    assert real_backchannels("M1", load_meeting(tmp_path, "M1"))[0].talker == "A"


def test_where_it_falls_separates_speech_pause_and_other():
    regions = [(0.0, 2.0), (3.0, 5.0)]
    real = lambda t: Real("M", "B", "A", t)
    assert where_it_falls(real(1.0), regions)[0] == "during speech"
    place, since, length = where_it_falls(real(2.4), regions)
    assert (place, round(since, 2), round(length, 2)) == ("in a pause", 0.4, 1.0)
    assert where_it_falls(real(9.0), regions)[0] == "other"


def test_describe_reports_counts_and_pause_offsets():
    regions = {("M", "A"): [(0.0, 2.0), (3.0, 5.0)]}
    reals = [Real("M", "B", "A", 2.4), Real("M", "B", "A", 1.0), Real("M", "B", None, 50.0)]
    text = "\n".join(describe(reals, regions, minutes=1.0))
    assert "3 listener backchannels" in text
    assert "in a pause: 1" in text
    assert "during speech: 1" in text


def test_score_counts_cues_near_real_backchannels_and_real_ones_near_cues():
    cues = {("M", "A"): [Cue(10.0, False), Cue(20.0, True)]}
    real = {("M", "A"): [10.3, 40.0]}
    s = score(cues, real, minutes=2.0)
    assert s.precision[0.5] == 0.5
    assert s.precision[0.2] == 0.0
    assert s.recall[0.5] == 0.5
    assert s.false_per_minute[0.5] == pytest.approx(0.5)
    assert s.trailing_share == 0.5


def test_random_cues_keep_the_count_and_stay_inside_the_talkers_speech():
    cues = {("M", "A"): [Cue(1.0, False)] * 5}
    out = random_cues(cues, {("M", "A"): [(10.0, 12.0), (50.0, 60.0)]})
    assert len(out[("M", "A")]) == 5
    assert all(10.0 <= c.time <= 60.0 for c in out[("M", "A")])


def test_describe_copes_with_a_single_backchannel_in_a_pause():
    regions = {("M", "A"): [(0.0, 2.0), (3.0, 5.0)]}
    text = "\n".join(describe([Real("M", "B", "A", 2.4)], regions, minutes=1.0))
    assert "0.40 s after it begins" in text
