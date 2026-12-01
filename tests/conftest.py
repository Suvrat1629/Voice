import logging

import pytest


@pytest.fixture(autouse=True)
def restore_root_logger():
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


@pytest.fixture(autouse=True)
def no_real_audio_devices(monkeypatch):
    from voice.audio import devices, session

    monkeypatch.setattr(devices, "choose_device", lambda device, kind: device)
    monkeypatch.setattr(session, "choose_device", lambda device, kind: device)
