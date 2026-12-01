import numpy as np
import pytest

from voice.audio.aec import (
    FRAME_MS,
    MAX_REFERENCE_S,
    EchoCancelError,
    EchoProcessor,
    LinearResampler,
    to_pcm,
)

RATE = 16000
FRAME = RATE * FRAME_MS // 1000


class RecordingCanceller:
    def __init__(self, gain=0.0):
        self.calls = []
        self.gain = gain

    def process(self, near, far):
        self.calls.append((near.copy(), far.copy()))
        return (near - (far * self.gain)).astype(np.int16)


def chunk(value, n=512):
    return np.full(n, value, dtype=np.float32)


def test_pcm_conversion_clips_instead_of_wrapping():
    pcm = to_pcm(np.array([0.5, 2.0, -2.0], dtype=np.float32))
    assert pcm.dtype == np.int16
    assert pcm[0] == 16384 and pcm[1] == 32767 and pcm[2] == -32768


def test_every_chunk_comes_back_the_same_length_even_though_frames_are_ten_ms():
    processor = EchoProcessor(RATE, RecordingCanceller())
    for _ in range(20):
        assert len(processor.process(chunk(0.1))) == 512


def test_the_microphone_signal_passes_through_in_order_with_ten_ms_of_delay():
    processor = EchoProcessor(RATE, RecordingCanceller())
    ramp = (np.arange(2048) / 4096).astype(np.float32)
    out = np.concatenate([processor.process(ramp[i : i + 512]) for i in range(0, 2048, 512)])
    assert not out[:FRAME].any()
    assert np.allclose(out[FRAME:], ramp[: 2048 - FRAME], atol=1e-3)


def test_frames_are_handed_to_the_canceller_with_the_reference_alongside():
    canceller = RecordingCanceller()
    processor = EchoProcessor(RATE, canceller)
    processor.push_reference(np.full(RATE // 10, 0.25, dtype=np.float32), RATE)
    processor.process(chunk(0.1, 320))
    assert len(canceller.calls) == 2
    near, far = canceller.calls[0]
    assert len(near) == FRAME and len(far) == FRAME
    assert far[0] == to_pcm(np.array([0.25], dtype=np.float32))[0]


def test_with_nothing_playing_the_reference_is_silence():
    canceller = RecordingCanceller()
    EchoProcessor(RATE, canceller).process(chunk(0.1, 320))
    assert all(not far.any() for _, far in canceller.calls)


def test_the_reference_is_consumed_in_order_and_runs_out_into_silence():
    canceller = RecordingCanceller()
    processor = EchoProcessor(RATE, canceller)
    processor.push_reference(np.full(FRAME + 40, 0.5, dtype=np.float32), RATE)
    processor.process(chunk(0.0, FRAME * 3))
    fars = [far for _, far in canceller.calls]
    assert fars[0].all()
    assert fars[1][:40].all() and not fars[1][40:].any()
    assert not fars[2].any()


def test_the_reference_backlog_is_capped():
    processor = EchoProcessor(RATE, RecordingCanceller())
    processor.push_reference(np.ones(int(RATE * (MAX_REFERENCE_S + 3)), dtype=np.float32), RATE)
    assert len(processor._reference) == int(MAX_REFERENCE_S * RATE)


def test_a_reference_at_another_rate_is_converted_to_the_microphone_rate():
    canceller = RecordingCanceller()
    processor = EchoProcessor(RATE, canceller)
    processor.push_reference(np.full(2400, 0.5, dtype=np.float32), 24000)
    assert abs(len(processor._reference) - 1600) <= 2


def test_resampler_keeps_the_output_length_proportional_across_blocks():
    resampler = LinearResampler(24000, 16000)
    signal = np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000).astype(np.float32)
    out = np.concatenate([resampler.process(signal[i : i + 1000]) for i in range(0, 24000, 1000)])
    assert abs(len(out) - 16000) <= 2


def test_resampler_blocks_join_without_a_click():
    resampler = LinearResampler(24000, 16000)
    signal = np.sin(np.arange(24000) * 2 * np.pi * 200 / 24000).astype(np.float32)
    whole = LinearResampler(24000, 16000).process(signal)
    pieces = np.concatenate([resampler.process(signal[i : i + 777]) for i in range(0, 24000, 777)])
    n = min(len(whole), len(pieces))
    assert np.allclose(whole[:n], pieces[:n], atol=1e-3)


def test_resampler_passes_through_when_rates_match():
    block = chunk(0.3, 100)
    assert LinearResampler(16000, 16000).process(block) is not None
    assert np.array_equal(LinearResampler(16000, 16000).process(block), block)


def test_a_missing_library_gives_a_helpful_error(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "pywebrtc_audio":
            raise ImportError
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(EchoCancelError, match="pywebrtc-audio"):
        EchoProcessor(RATE)


def synthetic_echo(seconds=6, delay_ms=60, gain=0.4, seed=1):
    rng = np.random.default_rng(seed)
    n = RATE * seconds
    envelope = (np.sin(np.arange(n) / RATE * 2 * np.pi * 1.3) > -0.3).astype(np.float32)
    speech = (rng.normal(0, 0.12, n) * envelope).astype(np.float32)
    echo = np.zeros(n, dtype=np.float32)
    shift = RATE * delay_ms // 1000
    echo[shift:] = speech[:-shift] * gain
    echo[shift + 7 :] += speech[: -shift - 7] * gain * 0.3
    return speech, echo


def run(processor, speech, mic, block=512):
    out = []
    for i in range(0, len(mic) - block + 1, block):
        processor.push_reference(speech[i : i + block], RATE)
        out.append(processor.process(mic[i : i + block]))
    return np.concatenate(out)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def test_the_real_canceller_removes_a_synthetic_echo():
    speech, echo = synthetic_echo()
    cleaned = run(EchoProcessor(RATE), speech, echo)
    tail = slice(RATE * 3, len(cleaned))
    assert rms(cleaned[tail]) < rms(echo[tail]) * 0.3


def test_the_real_canceller_tolerates_the_reference_being_early():
    speech, echo = synthetic_echo(delay_ms=250)
    cleaned = run(EchoProcessor(RATE), speech, echo)
    tail = slice(RATE * 4, len(cleaned))
    assert rms(cleaned[tail]) < rms(echo[tail]) * 0.5


def test_the_real_canceller_keeps_a_voice_that_talks_over_the_echo():
    speech, echo = synthetic_echo(seconds=8)
    t = np.arange(len(echo)) / RATE
    voice = (0.15 * np.sin(2 * np.pi * 300 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    span = slice(RATE * 5, RATE * 7)
    mic = echo.copy()
    mic[span] += voice[span]
    cleaned = run(EchoProcessor(RATE), speech, mic)
    assert rms(cleaned[span]) > rms(voice[span]) * 0.5


def test_the_resampler_loses_no_samples_when_blocks_are_smaller_than_the_step():
    resampler = LinearResampler(48000, 16000)
    out = np.concatenate([resampler.process(np.ones(2, dtype=np.float32)) for _ in range(2400)])
    assert abs(len(out) - 1600) <= 2
