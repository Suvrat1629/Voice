import pytest

from voice.errors import ConfigError
from voice.stages.providers import create_provider


class Thing:
    def __init__(self, cfg):
        self.cfg = cfg


class OtherError(ConfigError):
    pass


def test_builds_the_registered_provider_with_the_config():
    thing = create_provider("widget", "a", {"a": Thing}, "cfg")
    assert isinstance(thing, Thing)
    assert thing.cfg == "cfg"


def test_unknown_name_lists_the_valid_choices():
    with pytest.raises(ConfigError, match=r"Unknown widget provider 'zzz', choose one of \['a', 'b'\]"):
        create_provider("widget", "zzz", {"b": Thing, "a": Thing}, None)


def test_error_class_can_be_chosen():
    with pytest.raises(OtherError):
        create_provider("widget", "zzz", {"a": Thing}, None, OtherError)


def test_errors_raised_inside_a_provider_are_not_hidden():
    class Broken:
        def __init__(self, cfg):
            raise KeyError("inside")

    with pytest.raises(KeyError, match="inside"):
        create_provider("widget", "a", {"a": Broken}, None)
