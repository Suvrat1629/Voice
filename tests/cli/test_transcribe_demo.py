from types import SimpleNamespace

import numpy as np

from voice.cli import transcribe_demo
from voice.stages.backchannel import NoBackchannel
from voice.config import BackchannelConfig, TurnConfig, VadConfig
from voice.pipeline import Pipeline
from voice.stages.turn import SilenceRule
from voice.audio.wavio import write_wav


class FakeSTT:
    def __init__(self):
        self.loaded = False

    def load(self):
        self.loaded = True

    def transcribe(self, audio, sample_rate):
        assert self.loaded
        return SimpleNamespace(text=f"heard {len(audio)} samples")


def fake_pipeline(stt):
    return Pipeline(
        vad=None,
        stt=stt,
        end_of_turn=SilenceRule(TurnConfig()),
        backchannel=NoBackchannel(BackchannelConfig()),
        llm=None,
        tts=None,
        vad_cfg=VadConfig(),
        sample_rate=16000,
    )


def write_config(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    return config


def test_files_are_transcribed_and_printed(monkeypatch, tmp_path, capsys):
    stt = FakeSTT()
    monkeypatch.setattr(transcribe_demo, "build_pipeline", lambda cfg: fake_pipeline(stt))
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(1600, dtype="float32"), 16000)

    transcribe_demo.main(["--config", str(write_config(tmp_path)), str(wav)])

    assert f"{wav}: heard 1600 samples" in capsys.readouterr().out


def test_model_is_loaded_before_transcribing(monkeypatch, tmp_path):
    stt = FakeSTT()
    monkeypatch.setattr(transcribe_demo, "build_pipeline", lambda cfg: fake_pipeline(stt))
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(1600, dtype="float32"), 16000)

    transcribe_demo.main(["--config", str(write_config(tmp_path)), str(wav)])

    assert stt.loaded
