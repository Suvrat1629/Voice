import csv

import pytest

from voice.ami import (
    CSV_FIELDS,
    extract,
    find_pauses,
    load_all,
    load_meeting,
    meeting_splits,
    summarize,
    write_csv,
)

INF, BCK = "ami_da_4", "ami_da_1"


def write_speaker(root, meeting, letter, tokens, acts):
    """tokens: (kind, text, start, end); acts: (da_type, first_index, last_index)."""
    (root / "words").mkdir(exist_ok=True)
    (root / "dialogueActs").mkdir(exist_ok=True)
    pid = f"{meeting}.{letter}.words"
    lines = ['<nite:root nite:id="x" xmlns:nite="http://nite.sourceforge.net/">']
    for i, (kind, text, start, end) in enumerate(tokens):
        times = ""
        if start is not None:
            times = f' starttime="{start}" endtime="{end}"'
        extra = ' punc="true"' if kind == "punc" else ""
        tag = "vocalsound" if kind == "vocal" else "w"
        body = "/>" if kind == "vocal" else f">{text}</w>"
        lines.append(f'<{tag} nite:id="{pid}{i}"{times}{extra}{body}')
    lines.append("</nite:root>")
    (root / "words" / f"{pid}.xml").write_text("\n".join(lines))

    da = ['<nite:root nite:id="y" xmlns:nite="http://nite.sourceforge.net/">']
    for kind, first, last in acts:
        span = f"id({pid}{first})" + (f"..id({pid}{last})" if last != first else "")
        da.append(
            f'<dact nite:id="d"><nite:pointer role="da-aspect" href="da-types.xml#id({kind})"/>'
            f'<nite:child href="{pid}.xml#{span}"/></dact>'
        )
    da.append("</nite:root>")
    (root / "dialogueActs" / f"{meeting}.{letter}.dialog-act.xml").write_text("\n".join(da))


def pauses(root, meeting="M1"):
    speakers = load_meeting(root, meeting)
    regions = {letter: [(x.start, x.end) for x in s.words] for letter, s in speakers.items()}
    return find_pauses(meeting, "test", speakers, regions)


def w(text, start, end):
    return ("w", text, start, end)


def test_same_speaker_resuming_is_a_hold(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1), w("world", 1.5, 2)], [(INF, 0, 1)])
    hold = [p for p in pauses(tmp_path) if p.pause_start_s == 1][0]
    assert hold.label == "hold"
    assert hold.own_resume_s == pytest.approx(0.5)
    assert hold.last_words == "hello"


def test_another_speaker_starting_first_is_a_shift(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1)], [(INF, 0, 0)])
    write_speaker(tmp_path, "M1", "B", [w("yes", 1.4, 1.8)], [(INF, 0, 0)])
    shift = [p for p in pauses(tmp_path) if p.speaker == "A"][0]
    assert shift.label == "shift"
    assert shift.next_speaker == "B"
    assert shift.other_onset_s == pytest.approx(0.4)
    assert shift.own_resume_s is None


def test_a_backchannel_from_another_speaker_is_not_a_shift(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1), w("again", 1.5, 2)], [(INF, 0, 1)])
    write_speaker(tmp_path, "M1", "B", [w("mm", 1.2, 1.3)], [(BCK, 0, 0)])
    first = [p for p in pauses(tmp_path) if p.speaker == "A" and p.pause_start_s == 1][0]
    assert first.label == "hold"
    assert first.other_onset_s is None


def test_a_lone_backchannel_leaves_the_pause_unlabelled(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1)], [(INF, 0, 0)])
    write_speaker(tmp_path, "M1", "B", [w("mm", 1.2, 1.3)], [(BCK, 0, 0)])
    assert [p.label for p in pauses(tmp_path) if p.speaker == "A"] == ["none"]


def test_a_pause_after_the_speakers_own_backchannel_is_dropped(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("yeah", 0, 0.4), w("so", 1.5, 1.8)], [(BCK, 0, 0), (INF, 1, 1)])
    assert [p.pause_start_s for p in pauses(tmp_path)] == [1.8]


def test_speech_already_going_on_marks_the_pause_as_overlap(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1), w("again", 2, 2.5)], [(INF, 0, 1)])
    write_speaker(tmp_path, "M1", "B", [w("but", 0.8, 1.0), w("wait", 1.0, 1.9)], [(INF, 0, 1)])
    first = [p for p in pauses(tmp_path) if p.speaker == "A" and p.pause_start_s == 1][0]
    assert first.label == "overlap"


def test_short_gaps_are_not_pauses(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("one", 0, 1), w("two", 1.1, 2)], [(INF, 0, 1)])
    assert [p.pause_start_s for p in pauses(tmp_path)] == [2]


def test_punctuation_is_ignored_and_does_not_split_a_gap(tmp_path):
    tokens = [w("one", 0, 1), ("punc", ".", 1.0, 1.0), w("two", 1.6, 2)]
    write_speaker(tmp_path, "M1", "A", tokens, [(INF, 0, 2)])
    first = pauses(tmp_path)[0]
    assert first.own_resume_s == pytest.approx(0.6)
    assert first.last_words == "one"


def test_a_dialogue_act_range_can_span_a_vocal_sound(tmp_path):
    tokens = [w("yeah", 0, 0.5), ("vocal", "", 0.5, 0.8), w("right", 0.8, 1.2), w("so", 3, 3.4)]
    write_speaker(tmp_path, "M1", "A", tokens, [(BCK, 0, 2), (INF, 3, 3)])
    result = pauses(tmp_path)
    assert [p.pause_start_s for p in result] == [3.4]


def test_a_laugh_inside_a_pause_is_flagged(tmp_path):
    tokens = [w("one", 0, 1), ("vocal", "", 1.2, 1.8), w("two", 2, 2.5)]
    write_speaker(tmp_path, "M1", "A", tokens, [(INF, 0, 2)])
    assert pauses(tmp_path)[0].has_vocalsound


def test_words_without_times_are_skipped_and_counted(tmp_path):
    tokens = [w("one", 0, 1), ("w", "ghost", None, None), w("two", 1.5, 2)]
    write_speaker(tmp_path, "M1", "A", tokens, [(INF, 0, 2)])
    speakers = load_meeting(tmp_path, "M1")
    assert speakers["A"].skipped_words == 1
    assert [x.text for x in speakers["A"].words] == ["one", "two"]


def test_a_meeting_without_dialogue_acts_is_skipped_with_a_reason(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("one", 0, 1)], [(INF, 0, 0)])
    (tmp_path / "dialogueActs" / "M1.A.dialog-act.xml").unlink()
    loaded, skipped = load_all(tmp_path, {"M1": "test"})
    result = extract(loaded, skipped, {"M1": "test"}, {})
    assert result.pauses == []
    assert "M1" in result.skipped


def test_csv_and_summary(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("hello", 0, 1), w("world", 1.5, 2)], [(INF, 0, 1)])
    loaded, skipped = load_all(tmp_path, {"M1": "test"})
    result = extract(loaded, skipped, {"M1": "test"}, {"M1": {"A": [(0, 1), (1.5, 2)]}})
    out = tmp_path / "out" / "pauses.csv"
    write_csv(result.pauses, out)
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == CSV_FIELDS
    assert rows[0]["label"] == "hold"
    assert rows[1]["own_resume_s"] == ""
    text = summarize(result, {"M1": "test"})
    assert "test: 1 meetings, 2 pauses" in text
    assert "median hold gap: 0.50 s" in text


def test_splits_come_from_the_parquet_file_names(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    for name, meetings in [("validation-0.parquet", ["V1", "V1", "V2"]), ("test-0.parquet", ["T1"])]:
        pq.write_table(pa.table({"meeting_id": meetings}), tmp_path / name)
    assert meeting_splits(tmp_path) == {"V1": "validation", "V2": "validation", "T1": "test"}


def test_a_meeting_in_two_splits_is_an_error(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    for name in ("validation-0.parquet", "test-0.parquet"):
        pq.write_table(pa.table({"meeting_id": ["X"]}), tmp_path / name)
    with pytest.raises(ValueError, match="both"):
        meeting_splits(tmp_path)


def test_a_gap_inside_one_dialogue_act_is_marked_inside(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("rubber", 0, 1), w("case", 1.5, 2)], [(INF, 0, 1)])
    assert pauses(tmp_path)[0].inside_act


def test_a_gap_between_two_dialogue_acts_is_not_inside(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("one", 0, 1), w("two", 1.5, 2)], [(INF, 0, 0), (INF, 1, 1)])
    first = pauses(tmp_path)[0]
    assert first.label == "hold"
    assert not first.inside_act


def test_the_last_word_of_a_speaker_is_not_inside_an_act(tmp_path):
    write_speaker(tmp_path, "M1", "A", [w("end", 0, 1)], [(INF, 0, 0)])
    assert not pauses(tmp_path)[0].inside_act
