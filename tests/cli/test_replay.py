import json
from types import SimpleNamespace

import numpy as np
import pytest

from voice.cli import replay
from voice.agent import TurnResult
from voice.stages.backchannel import NoBackchannel
from voice.config import BackchannelConfig, TurnConfig, VadConfig
from voice.errors import ConfigError
from voice.pipeline import Pipeline
from voice.stages.tts import SpeechChunk
from voice.stages.turn import SilenceRule
from voice.audio.wavio import write_wav


class ValueAsProbabilityVad:
    chunk_samples = 512
    sample_rate = 16000

    def reset(self):
        pass

    def probability(self, chunk):
        return float(chunk[0])


class FakeSTT:
    def load(self):
        pass

    def transcribe(self, audio, sample_rate):
        return SimpleNamespace(text="Yesterday I go", elapsed_s=0.4)


class FakeLLM:
    def load(self):
        pass

    def stream(self, messages):
        yield "Oh, you "
        yield "went?"


class FakeTTS:
    def load(self):
        pass

    def synthesize(self, text):
        return SpeechChunk(np.ones(10, dtype="float32"), 22050)


def fake_pipeline():
    return Pipeline(
        vad=ValueAsProbabilityVad(),
        stt=FakeSTT(),
        end_of_turn=SilenceRule(TurnConfig()),
        backchannel=NoBackchannel(BackchannelConfig()),
        llm=FakeLLM(),
        tts=FakeTTS(),
        vad_cfg=VadConfig(),
        sample_rate=16000,
    )


def write_wav_with_utterances(path, count):
    one = [0.0] * 5 + [0.9] * 10 + [0.0] * 25
    probabilities = one * count
    samples = np.concatenate([np.full(512, p, dtype="float32") for p in probabilities])
    write_wav(path, samples, 16000)


def setup(monkeypatch, tmp_path, utterances=2, pipeline=None):
    monkeypatch.setattr(replay, "build_pipeline", lambda cfg: pipeline or fake_pipeline())
    wav = tmp_path / "in.wav"
    write_wav_with_utterances(wav, utterances)
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    return str(wav), str(config)


def test_each_utterance_becomes_a_turn(monkeypatch, tmp_path, capsys):
    wav, config = setup(monkeypatch, tmp_path, utterances=2)
    replay.main([wav, "--config", config])
    out = capsys.readouterr().out
    assert "Turn 1: Yesterday I go" in out
    assert "Turn 2: Yesterday I go" in out
    assert "bot: Oh, you went?" in out
    assert '"turns": 2' in out


def test_timing_breakdown_is_printed_per_turn(monkeypatch, tmp_path, capsys):
    wav, config = setup(monkeypatch, tmp_path, utterances=1)
    replay.main([wav, "--config", config])
    out = capsys.readouterr().out
    assert "turn end after 704 ms silence" in out
    assert "stt 0.40 s" in out
    assert "llm first token" in out
    assert "over 1 sentences" in out
    assert "first audio" in out


def test_replay_is_silent_unless_asked_to_play(monkeypatch, tmp_path):
    played = []
    monkeypatch.setattr(replay, "play", lambda cfg, samples, rate: played.append(rate))
    wav, config = setup(monkeypatch, tmp_path, utterances=1)

    replay.main([wav, "--config", config])
    assert played == []

    replay.main([wav, "--config", config, "--play"])
    assert played == [22050]


def test_results_are_written_as_json(monkeypatch, tmp_path):
    wav, config = setup(monkeypatch, tmp_path, utterances=2)
    out = tmp_path / "results" / "run.json"

    replay.main([wav, "--config", config, "--out", str(out)])

    data = json.loads(out.read_text())
    assert data["wav"] == wav
    assert data["providers"]["turn"] == "silence"
    assert data["providers"]["tts"] == "kokoro"
    assert len(data["turns"]) == 2
    assert data["turns"][0]["user_text"] == "Yesterday I go"
    assert data["summary"]["turns"] == 2


def test_a_file_with_no_speech_gives_zero_turns(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(replay, "build_pipeline", lambda cfg: fake_pipeline())
    wav = tmp_path / "quiet.wav"
    write_wav(wav, np.zeros(16000, dtype="float32"), 16000)
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')

    replay.main([str(wav), "--config", str(config)])

    assert '"turns": 0' in capsys.readouterr().out


def test_wrong_sample_rate_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "build_pipeline", lambda cfg: fake_pipeline())
    wav = tmp_path / "x.wav"
    write_wav(wav, np.zeros(4410, dtype="float32"), 44100)
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    with pytest.raises(SystemExit, match="44100 Hz"):
        replay.main([str(wav), "--config", str(config)])


def test_config_errors_become_a_clean_exit(monkeypatch, tmp_path):
    def broken(cfg):
        raise ConfigError("no key")

    monkeypatch.setattr(replay, "build_pipeline", broken)
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    with pytest.raises(SystemExit, match="no key"):
        replay.main([str(tmp_path / "x.wav"), "--config", str(config)])


def result(first_audio_s, stt_s=0.5):
    return TurnResult("a", "b", 704, 0.0, stt_s, 0.2, 0.3, 0.1, 1, first_audio_s)


def test_summary_uses_medians():
    summary = replay.summarize([result(1.0), result(5.0), result(2.0)])
    assert summary["turns"] == 3
    assert summary["median_first_audio_s"] == 2.0


def test_summary_of_nothing():
    assert replay.summarize([]) == {"turns": 0}


def test_format_handles_a_missing_first_token():
    text = replay.format_turn(1, TurnResult("a", "b", 704, 0.0, 0.5, None, 0.3, 0.1, 1, 1.0))
    assert "llm first token n/a" in text


def test_format_handles_a_missing_first_audio():
    text = replay.format_turn(1, TurnResult("a", "b", 704, 0.0, 0.5, 0.2, 0.3, 0.1, 0, None))
    assert "first audio n/a" in text


def test_summary_ignores_turns_with_no_audio():
    summary = replay.summarize([result(None), result(2.0)])
    assert summary["median_first_audio_s"] == 2.0
