from types import SimpleNamespace

import numpy as np

from voice import transcribe_demo
from voice.wavio import write_wav


class FakeSTT:
    def __init__(self, cfg):
        self.loaded = False
        self.seen = []

    def load(self):
        self.loaded = True

    def transcribe(self, audio, sample_rate):
        self.seen.append((len(audio), sample_rate))
        return SimpleNamespace(text=f"heard {len(audio)} samples")


def write_config(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    return config


def test_files_are_transcribed_and_printed(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(transcribe_demo, "FasterWhisperSTT", FakeSTT)
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(1600, dtype="float32"), 16000)

    transcribe_demo.main(["--config", str(write_config(tmp_path)), str(wav)])

    out = capsys.readouterr().out
    assert f"{wav}: heard 1600 samples" in out


def test_model_is_loaded_before_transcribing(monkeypatch, tmp_path):
    created = []

    class Recording(FakeSTT):
        def __init__(self, cfg):
            super().__init__(cfg)
            created.append(self)

    monkeypatch.setattr(transcribe_demo, "FasterWhisperSTT", Recording)
    wav = tmp_path / "a.wav"
    write_wav(wav, np.zeros(1600, dtype="float32"), 16000)

    transcribe_demo.main(["--config", str(write_config(tmp_path)), str(wav)])

    assert created[0].loaded
