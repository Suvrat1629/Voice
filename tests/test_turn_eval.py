import csv

import pytest

from voice.turn_eval import (
    TIMEOUT_S,
    compare,
    read_pauses,
    sample,
    silence_decision,
    smart_turn_decision,
    summarize,
)

INF = float("inf")


def row(label, gap, probs=None):
    return {"label": label, "gap": gap, "probs": probs or {}}


def test_silence_decides_only_when_the_pause_lasts_long_enough():
    assert silence_decision(row("hold", 0.9), 0.7) == 0.7
    assert silence_decision(row("hold", 0.5), 0.7) is None


def test_smart_turn_decides_at_the_first_check_above_the_threshold():
    r = row("shift", INF, {"0.2": 0.1, "0.4": 0.8, "0.6": 0.9})
    assert smart_turn_decision(r, 0.7) == 0.4
    assert smart_turn_decision(r, 0.95) == TIMEOUT_S


def test_smart_turn_falls_back_to_the_timeout_only_if_the_pause_lasts_that_long():
    assert smart_turn_decision(row("hold", 1.2, {"0.2": 0.1}), 0.5) is None
    assert smart_turn_decision(row("hold", 5.0, {"0.2": 0.1}), 0.5) == TIMEOUT_S


def test_summary_counts_interruptions_missed_replies_and_delay():
    rows = [
        row("hold", 1.0),
        row("hold", 0.3),
        row("shift", INF),
        row("shift", 0.4),
    ]
    out = summarize(rows, lambda r: silence_decision(r, 0.5), "silence 0.5 s")
    assert out.false_interruptions == 0.5
    assert out.missed == 0.5
    assert out.median_delay == pytest.approx(0.5)
    assert (out.holds, out.shifts) == (2, 2)


def test_compare_lists_every_silence_wait_and_threshold():
    names = [o.method for o in compare([row("hold", 1.0), row("shift", INF)])]
    assert "silence 0.7 s" in names
    assert "smart turn >= 0.5" in names


def write_pauses(path, rows):
    fields = ["meeting", "split", "speaker", "pause_start_s", "own_resume_s", "other_onset_s",
              "next_speaker", "label", "has_vocalsound", "inside_act", "last_words"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def test_only_mid_thought_holds_and_shifts_of_the_split_are_read(tmp_path):
    base = {"meeting": "M1", "split": "test", "speaker": "A", "pause_start_s": "5",
            "has_vocalsound": "False", "inside_act": "True"}
    write_pauses(tmp_path / "p.csv", [
        {**base, "label": "hold", "own_resume_s": "0.5"},
        {**base, "label": "hold", "own_resume_s": "0.5", "inside_act": "False"},
        {**base, "label": "shift", "own_resume_s": "", "other_onset_s": "0.4"},
        {**base, "label": "overlap"},
        {**base, "label": "hold", "own_resume_s": "0.5", "split": "validation"},
        {**base, "label": "hold", "own_resume_s": "0.5", "has_vocalsound": "True"},
    ])
    pauses = read_pauses(tmp_path / "p.csv", "test")
    assert [(p.label, p.gap) for p in pauses] == [("hold", 0.5), ("shift", INF)]
    assert pauses[1].human_gap == 0.4


def test_sampling_takes_up_to_the_limit_from_each_label():
    from voice.turn_eval import Pause

    pauses = [Pause("M", "A", i, 1.0, "hold", None) for i in range(10)]
    pauses += [Pause("M", "A", i, INF, "shift", 0.3) for i in range(3)]
    chosen = sample(pauses, 5)
    assert [p.label for p in chosen].count("hold") == 5
    assert [p.label for p in chosen].count("shift") == 3
