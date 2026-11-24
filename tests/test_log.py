import logging

import pytest

from voice.config import LoggingConfig
from voice.log import setup_logging


def test_writes_to_log_file(tmp_path):
    log_file = tmp_path / "nested" / "voice.log"
    setup_logging(LoggingConfig(level="INFO", file=str(log_file)))
    logging.getLogger("test").info("hello log")
    for handler in logging.getLogger().handlers:
        handler.flush()
    assert "hello log" in log_file.read_text()


def test_level_is_applied(tmp_path):
    setup_logging(LoggingConfig(level="WARNING", file=None))
    assert logging.getLogger().level == logging.WARNING


def test_no_file_handler_when_file_is_none():
    setup_logging(LoggingConfig(level="INFO", file=None))
    kinds = [type(h) for h in logging.getLogger().handlers]
    assert logging.FileHandler not in kinds


def test_repeated_setup_does_not_duplicate_handlers(tmp_path):
    cfg = LoggingConfig(level="INFO", file=str(tmp_path / "a.log"))
    setup_logging(cfg)
    setup_logging(cfg)
    assert len(logging.getLogger().handlers) == 2


def test_invalid_level_raises():
    with pytest.raises(ValueError, match="Invalid log level"):
        setup_logging(LoggingConfig(level="LOUD", file=None))
