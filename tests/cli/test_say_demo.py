import numpy as np
import pytest

from voice.cli import say_demo
from voice.stages.tts import SpeechChunk


class FakeTTS:
    result = SpeechChunk(np.ones(100, dtype="float32"), 22050)

    def __init__(self, cfg):
        pass

    def synthesize(self, text):
        self.text = text
        return FakeTTS.result


def write_config(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    return str(config)


def test_text_is_spoken_at_the_voice_sample_rate(monkeypatch, tmp_path):
    played = []
    monkeypatch.setattr(say_demo, "create_tts", FakeTTS)
    monkeypatch.setattr(say_demo, "play", lambda cfg, samples, rate: played.append((samples, rate)))

    say_demo.main(["--config", write_config(tmp_path), "hello"])

    assert played[0][1] == 22050
    assert len(played[0][0]) == 100


def test_nothing_to_say_exits(monkeypatch, tmp_path):
    class Silent(FakeTTS):
        def synthesize(self, text):
            return None

    monkeypatch.setattr(say_demo, "create_tts", Silent)
    with pytest.raises(SystemExit, match="Nothing to say"):
        say_demo.main(["--config", write_config(tmp_path), " "])
