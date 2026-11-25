from contextlib import contextmanager

import numpy as np

from voice import listen_demo
from voice.wavio import read_wav


class ValueAsProbabilityVad:
    chunk_samples = 512
    sample_rate = 16000

    def probability(self, chunk):
        return float(chunk[0])


def test_demo_saves_one_wav_per_utterance(monkeypatch, tmp_path):
    probabilities = [0.0] * 5 + [0.9] * 10 + [0.0] * 25
    chunks = [np.full(512, p, dtype="float32") for p in probabilities]

    @contextmanager
    def fake_mic(cfg, chunk_samples):
        yield iter(chunks)

    monkeypatch.setattr(listen_demo, "SileroVAD", ValueAsProbabilityVad)
    monkeypatch.setattr(listen_demo, "mic_chunks", fake_mic)
    config = tmp_path / "config.toml"
    config.write_text(f'[logging]\nfile = "{tmp_path / "v.log"}"\n')
    out = tmp_path / "saved"

    listen_demo.main(["--config", str(config), "--save-dir", str(out)])

    files = list(out.glob("*.wav"))
    assert len(files) == 1
    samples, rate = read_wav(files[0])
    assert rate == 16000
    assert len(samples) > 10 * 512
