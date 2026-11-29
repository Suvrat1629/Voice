import json
from types import SimpleNamespace

import pytest

from voice import benchmarks
from voice.cli import bench


def args(tmp_path, **kwargs):
    base = dict(
        clips=str(tmp_path), repeats=1, limit=None, out=None, baseline=None, tolerance=0.2, realtime=True
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def row(first_audio=1.0):
    return {
        "wav": "a.wav", "run": 1, "user_text": "hi", "turn_wait_s": 0.7, "stt_s": 0.5,
        "llm_first_token_s": 0.2, "tts_s": 0.4, "first_audio_s": first_audio,
        "total_response_s": 0.7 + first_audio, "sentences": 1,
    }


def test_find_wavs_returns_sorted_wav_files_only(tmp_path):
    (tmp_path / "b.wav").write_bytes(b"")
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in bench.find_wavs(str(tmp_path), None)] == ["a.wav", "b.wav"]
    assert [p.name for p in bench.find_wavs(str(tmp_path), 1)] == ["a.wav"]


def test_latency_command_needs_clips(tmp_path):
    with pytest.raises(SystemExit, match="No WAV files"):
        bench.command_latency(args(tmp_path), None, None)


def test_latency_command_prints_and_saves(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.wav").write_bytes(b"")
    monkeypatch.setattr(benchmarks, "run_latency", lambda *a: [row(1.0), row(1.2)])
    out = tmp_path / "out" / "latency.json"
    cfg = SimpleNamespace(turn=SimpleNamespace(speculate_after_ms=200))
    code = bench.command_latency(args(tmp_path, out=str(out)), cfg, None)
    assert code == 0
    saved = json.loads(out.read_text())
    assert saved["summary"]["first_audio_s"]["n"] == 2
    assert "first_audio_s" in capsys.readouterr().out


def test_latency_command_fails_when_slower_than_the_baseline(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.wav").write_bytes(b"")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"summary": benchmarks.summarize_latency([row(1.0)])}))
    monkeypatch.setattr(benchmarks, "run_latency", lambda *a: [row(2.0)])
    code = bench.command_latency(args(tmp_path, baseline=str(baseline)), None, None)
    assert code == 1
    assert "Slower than the baseline" in capsys.readouterr().out


def test_latency_command_passes_when_within_the_baseline(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.wav").write_bytes(b"")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"summary": benchmarks.summarize_latency([row(1.0)])}))
    monkeypatch.setattr(benchmarks, "run_latency", lambda *a: [row(1.05)])
    assert bench.command_latency(args(tmp_path, baseline=str(baseline)), None, None) == 0
    assert "Within 20%" in capsys.readouterr().out
