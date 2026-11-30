import struct

import numpy as np
import pytest

from voice.ami_audio import (
    decode_wav,
    load_regions,
    merge,
    raise_level,
    save_regions,
    speaker_letters,
    speech_regions,
)


class FakeVAD:
    chunk_samples = 512

    def __init__(self, loud):
        self.loud = loud
        self.resets = 0

    def reset(self):
        self.resets += 1

    def probability(self, chunk):
        return 1.0 if np.abs(chunk).max() > 0.1 else 0.0


def clip(pattern):
    return np.concatenate([np.full(512, 0.5 if p else 0.0, dtype="float32") for p in pattern])


def test_speech_regions_are_offset_by_the_clip_start():
    regions = speech_regions(clip([0, 1, 1, 1, 1, 0]), FakeVAD(0.1), 0.5, offset=10.0)
    assert regions == [(pytest.approx(10.032), pytest.approx(10.16))]


def test_a_blip_shorter_than_three_chunks_is_not_speech():
    assert speech_regions(clip([0, 1, 1, 0, 0]), FakeVAD(0.1), 0.5, offset=0) == []


def test_speech_that_runs_to_the_end_of_the_clip_is_kept():
    regions = speech_regions(clip([0, 0, 1, 1, 1]), FakeVAD(0.1), 0.5, offset=0)
    assert regions == [(pytest.approx(0.064), pytest.approx(0.16))]


def test_the_detector_is_reset_for_every_clip():
    vad = FakeVAD(0.1)
    speech_regions(clip([1, 1, 1]), vad, 0.5, 0)
    speech_regions(clip([1, 1, 1]), vad, 0.5, 5)
    assert vad.resets == 2


def test_overlapping_and_touching_regions_merge():
    assert merge([(3, 4), (0, 1), (1, 2), (1.5, 2.5)]) == [(0, 2.5), (3, 4)]


def wav(samples, tag, bits, rate=16000):
    body = samples.tobytes()
    fmt = struct.pack("<HHIIHH", tag, 1, rate, rate * bits // 8, bits // 8, bits)
    chunks = b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def test_16_bit_wav_bytes_decode_to_float_samples():
    data = wav(np.array([0, 16384, -16384], dtype="<i2"), 1, 16)
    assert decode_wav(data).tolist() == [0.0, 0.5, -0.5]


def test_32_bit_float_wav_bytes_decode_unchanged():
    data = wav(np.array([0.25, -0.5], dtype="<f4"), 3, 32)
    assert decode_wav(data).tolist() == [0.25, -0.5]


def test_wav_with_another_sample_rate_is_rejected():
    with pytest.raises(ValueError):
        decode_wav(wav(np.zeros(2, dtype="<i2"), 1, 16, rate=8000))


def test_something_that_is_not_a_wav_is_rejected():
    with pytest.raises(ValueError):
        decode_wav(b"not audio at all")


def test_speaker_letters_come_from_the_meeting_metadata(tmp_path):
    folder = tmp_path / "corpusResources"
    folder.mkdir()
    (folder / "meetings.xml").write_text(
        '<root><meeting observation="M1">'
        '<speaker nxt_agent="A" global_name="FEE001"/><speaker nxt_agent="B" global_name="MEE002"/>'
        "</meeting></root>"
    )
    assert speaker_letters(tmp_path) == {("M1", "FEE001"): "A", ("M1", "MEE002"): "B"}


def test_regions_survive_a_save_and_load(tmp_path):
    regions = {"M1": {"A": [(0.5, 1.5), (2.0, 3.0)]}}
    save_regions(regions, tmp_path / "sub" / "r.json")
    assert load_regions(tmp_path / "sub" / "r.json") == regions


def test_quiet_clips_are_raised_towards_the_target_peak():
    out = raise_level(np.array([0.0, 0.015, -0.01], dtype="float32"))
    assert float(np.abs(out).max()) == pytest.approx(0.3)


def test_the_gain_is_capped_so_noise_is_not_blown_up():
    out = raise_level(np.array([0.0, 0.0001], dtype="float32"))
    assert float(np.abs(out).max()) == pytest.approx(0.002)


def test_loud_clips_are_turned_down_to_the_target_and_silence_is_left_alone():
    assert float(np.abs(raise_level(np.array([0.9], dtype="float32"))).max()) == pytest.approx(0.3)
    assert raise_level(np.zeros(4, dtype="float32")).tolist() == [0.0] * 4


def speaker_with(clips):
    from voice.ami_audio import SpeakerAudio

    speaker = SpeakerAudio()
    for begin, samples in clips:
        speaker.add(begin, np.asarray(samples, dtype="float32"))
    speaker.finish()
    speaker.noise = 1e-4
    return speaker


def test_a_window_places_each_clip_at_its_time_and_fills_gaps_with_quiet_noise():
    speaker = speaker_with([(1.0, np.full(16000, 0.5))])
    out = speaker.window(end=3.0, seconds=3.0, rng=np.random.default_rng(0))
    assert len(out) == 48000
    assert out[16000:32000] == pytest.approx(0.5, abs=1e-3)
    assert np.abs(out[:16000]).max() < 0.01
    assert np.abs(out[32000:]).max() < 0.01


def test_a_clip_that_starts_before_the_window_is_cut_at_the_window_start():
    speaker = speaker_with([(0.0, np.concatenate([np.full(16000, 0.2), np.full(16000, 0.7)]))])
    out = speaker.window(end=2.0, seconds=1.0, rng=np.random.default_rng(0))
    assert out == pytest.approx(0.7, abs=1e-3)


def test_a_clip_after_the_window_end_is_left_out():
    speaker = speaker_with([(5.0, np.full(16000, 0.9))])
    out = speaker.window(end=2.0, seconds=1.0, rng=np.random.default_rng(0))
    assert np.abs(out).max() < 0.01


def test_the_noise_floor_comes_from_the_quietest_frames_of_the_clips():
    from voice.ami_audio import SpeakerAudio

    speaker = SpeakerAudio()
    quiet_then_loud = np.concatenate([np.full(32000, 0.002), np.full(32000, 0.4)]).astype("float32")
    speaker.add(0.0, quiet_then_loud)
    speaker.finish()
    assert speaker.noise == pytest.approx(0.002, rel=0.1)
