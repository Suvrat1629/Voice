import numpy as np

from voice.cli import hello
def test_hello_records_then_plays_back(monkeypatch, tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        '[audio]\nhello_seconds = 1.0\n[logging]\nfile = "' + str(tmp_path / "v.log") + '"\n'
    )
    recorded = np.full((16000, 1), 0.5, dtype="float32")
    calls = []
    monkeypatch.setattr(hello, "record", lambda cfg, seconds: calls.append(("record", seconds)) or recorded)
    monkeypatch.setattr(hello, "play", lambda cfg, samples: calls.append(("play", samples)))

    hello.main(["--config", str(config)])

    assert calls[0] == ("record", 1.0)
    assert calls[1][0] == "play"
    assert calls[1][1] is recorded
