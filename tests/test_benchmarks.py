import numpy as np
import pytest

from voice import benchmarks
from voice.agent import TurnResult
from voice.config import TurnConfig, VadConfig


def result(first_audio_s=1.0, wait_ms=704.0):
    return TurnResult("hi", "hello", wait_ms, 0.0, 0.5, 0.2, 0.3, 0.4, 2, first_audio_s)


def test_percentile_interpolates():
    assert benchmarks.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert benchmarks.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.9) == pytest.approx(4.6)
    assert benchmarks.percentile([7.0], 0.9) == 7.0


def test_stats_reports_the_spread():
    value = benchmarks.stats([3.0, 1.0, 2.0])
    assert value["n"] == 3
    assert value["median"] == 2.0
    assert value["min"] == 1.0 and value["max"] == 3.0


def test_latency_row_adds_the_silence_wait_to_the_first_audio():
    row = benchmarks.latency_row("a.wav", 1, result(first_audio_s=1.5, wait_ms=700))
    assert row["total_response_s"] == pytest.approx(2.2)
    assert row["first_audio_s"] == 1.5
    assert row["wav"] == "a.wav" and row["run"] == 1


def test_latency_row_without_audio_has_no_total():
    row = benchmarks.latency_row("a.wav", 1, result(first_audio_s=None))
    assert row["total_response_s"] is None


def test_summarize_ignores_missing_values():
    rows = [
        benchmarks.latency_row("a", 1, result(1.0)),
        benchmarks.latency_row("a", 2, result(3.0)),
        benchmarks.latency_row("a", 3, result(None)),
    ]
    summary = benchmarks.summarize_latency(rows)
    assert summary["first_audio_s"]["n"] == 2
    assert summary["first_audio_s"]["median"] == 2.0
    assert summary["stt_s"]["n"] == 3


def make_summary(first_audio):
    return {"first_audio_s": benchmarks.stats([first_audio])}


def test_a_small_change_is_within_the_tolerance():
    assert benchmarks.compare_to_baseline(make_summary(1.1), make_summary(1.0), 0.2) == []


def test_a_slowdown_beyond_the_tolerance_is_reported():
    problems = benchmarks.compare_to_baseline(make_summary(1.5), make_summary(1.0), 0.2)
    assert len(problems) == 1
    assert "first_audio_s" in problems[0]


def test_getting_faster_is_not_a_problem():
    assert benchmarks.compare_to_baseline(make_summary(0.5), make_summary(1.0), 0.2) == []


def test_metrics_missing_from_the_baseline_are_skipped():
    assert benchmarks.compare_to_baseline(make_summary(9.0), {}, 0.2) == []


def test_format_latency_lists_every_metric():
    text = benchmarks.format_latency(make_summary(1.25))
    assert "metric" in text and "first_audio_s" in text and "1.25s" in text


def chunks_of(value, count):
    return [np.full(512, value, dtype="float32") for _ in range(count)]


def test_paced_source_releases_chunks_on_a_schedule():
    source = benchmarks.PacedSource(chunks_of(0.1, 3), 0.02)
    start = source.start()
    got = [source.get(1.0) for _ in range(3)]
    assert all(chunk is not None for chunk in got)
    import time

    assert time.perf_counter() - start >= 0.04 - 0.005


def test_paced_source_times_out_when_the_next_chunk_is_far_away():
    source = benchmarks.PacedSource(chunks_of(0.1, 2), 5.0)
    source.start()
    assert source.get(1.0) is not None
    assert source.get(0.01) is None


def test_paced_source_returns_nothing_when_exhausted():
    source = benchmarks.PacedSource(chunks_of(0.1, 1), 0.001)
    assert source.get(0.01) is not None
    assert source.get(0.01) is None


def test_recording_speaker_remembers_when_it_was_held_and_released():
    speaker = benchmarks.RecordingSpeaker()
    assert speaker.first("hold") is None
    speaker.hold(True)
    speaker.hold(False)
    assert speaker.first("hold") <= speaker.first("release")


class ValueVad:
    chunk_samples = 512

    def reset(self):
        pass

    def probability(self, chunk):
        return float(chunk[0])


def clip(silence_chunks, speech_chunks):
    return np.concatenate(
        [np.zeros(512 * silence_chunks, dtype="float32"), np.full(512 * speech_chunks, 0.9, dtype="float32")]
    )


def test_speech_onset_is_the_first_speech_chunk():
    onset = benchmarks.speech_onset_s(ValueVad(), clip(5, 10), 16000, 0.5)
    assert onset == pytest.approx(5 * 512 / 16000)


def test_speech_onset_is_none_for_silence():
    assert benchmarks.speech_onset_s(ValueVad(), clip(10, 0), 16000, 0.5) is None


def run_barge_in(samples, verdict):
    return benchmarks.measure_barge_in(
        ValueVad(), lambda audio: verdict, VadConfig(), TurnConfig(), samples, 16000,
        lead_s=0.2, tail_s=0.3, chunk_s=0.002,
    )


def test_a_real_interruption_is_held_and_then_cancelled():
    outcome = run_barge_in(clip(2, 40), True)
    assert outcome["interrupted"] is True
    assert outcome["held"] is True
    assert outcome["silent_after_s"] >= 0
    assert outcome["stopped_after_s"] >= outcome["silent_after_s"]


def test_a_reaction_is_held_and_then_released():
    outcome = run_barge_in(clip(2, 20), False)
    assert outcome["interrupted"] is False
    assert outcome["held"] is True
    assert outcome["released"] is True
    assert outcome["stopped_after_s"] is None


def test_speech_that_is_too_short_never_holds_the_bot():
    outcome = run_barge_in(clip(2, 5), True)
    assert outcome["interrupted"] is False
    assert outcome["held"] is False
    assert outcome["silent_after_s"] is None


def test_a_clip_without_speech_is_skipped():
    assert "skipped" in run_barge_in(clip(10, 0), True)


def test_barge_in_summary_counts_correct_decisions():
    rows = [
        {"expected": "interruption", "interrupted": True, "silent_after_s": 0.4, "stopped_after_s": 0.8},
        {"expected": "interruption", "interrupted": False, "silent_after_s": 0.4, "stopped_after_s": None},
        {"expected": "reaction", "interrupted": False, "silent_after_s": 0.4, "stopped_after_s": None},
        {"expected": "reaction", "skipped": "no speech found"},
    ]
    summary = benchmarks.barge_in_rows_to_summary(rows)
    assert summary["interruption"]["clips"] == 2
    assert summary["interruption"]["correct"] == 1
    assert summary["reaction"]["clips"] == 1
    assert summary["reaction"]["correct"] == 1
    assert summary["interruption"]["silent_after_s"]["n"] == 2


def test_paced_releases_chunks_on_a_schedule():
    ticks = {"now": 0.0}
    slept = []

    def clock():
        return ticks["now"]

    def sleep(seconds):
        slept.append(seconds)
        ticks["now"] += seconds

    out = list(benchmarks.paced([1, 2, 3, 4], 0.5, clock, sleep))
    assert out == [1, 2, 3, 4]
    assert ticks["now"] == pytest.approx(1.5)
    assert sum(slept) == pytest.approx(1.5)


def test_paced_does_not_sleep_when_already_behind():
    ticks = {"now": 0.0}

    def clock():
        ticks["now"] += 1.0
        return ticks["now"]

    slept = []
    list(benchmarks.paced([1, 2, 3], 0.1, clock, slept.append))
    assert slept == []
