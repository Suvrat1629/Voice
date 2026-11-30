import os
from types import SimpleNamespace

import pytest

from voice.audio.echo import (
    SINK,
    SOURCE,
    EchoCancelError,
    EchoCanceller,
    echo_session,
    target_node,
)
from voice.config import AudioConfig


class FakePactl:
    def __init__(self, modules="", appear_after=0, fail_on=None, missing=False):
        self.calls = []
        self.modules = modules
        self.appear_after = appear_after
        self.fail_on = fail_on
        self.missing = missing
        self.listings = 0

    def __call__(self, command, capture_output, text):
        if self.missing:
            raise FileNotFoundError
        args = command[1:]
        self.calls.append(args)
        if self.fail_on and args[0] == self.fail_on:
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")
        if args[:3] == ["list", "short", "modules"]:
            return SimpleNamespace(returncode=0, stdout=self.modules, stderr="")
        if args[0] == "get-default-source":
            return SimpleNamespace(returncode=0, stdout="real_mic\n", stderr="")
        if args[0] == "get-default-sink":
            return SimpleNamespace(returncode=0, stdout="real_speaker\n", stderr="")
        if args[0] == "load-module":
            return SimpleNamespace(returncode=0, stdout="42\n", stderr="")
        if args[:3] == ["list", "short", "sources"]:
            self.listings += 1
            ready = self.listings > self.appear_after
            return SimpleNamespace(returncode=0, stdout=SOURCE if ready else "", stderr="")
        if args[:3] == ["list", "short", "sinks"]:
            return SimpleNamespace(returncode=0, stdout=SINK if self.listings > self.appear_after else "", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


def canceller(pactl, clock=None):
    ticks = iter(range(1000))
    return EchoCanceller(run=pactl, sleep=lambda s: None, clock=clock or (lambda: next(ticks) / 10))


def test_start_loads_the_module_around_the_current_default_devices():
    pactl = FakePactl()
    canceller(pactl).start()
    load = next(c for c in pactl.calls if c[0] == "load-module")
    assert load[1] == "module-echo-cancel"
    assert "aec_method=webrtc" in load
    assert "source_master=real_mic" in load
    assert "sink_master=real_speaker" in load
    assert f"source_name={SOURCE}" in load and f"sink_name={SINK}" in load


def test_stop_unloads_the_module_it_loaded_once():
    pactl = FakePactl()
    ec = canceller(pactl)
    ec.start()
    ec.stop()
    ec.stop()
    assert [c for c in pactl.calls if c[0] == "unload-module"] == [["unload-module", "42"]]


def test_a_module_left_over_from_a_crashed_run_is_removed_first():
    stale = f"7\tmodule-echo-cancel\taec_method=webrtc source_name={SOURCE}\n9\tmodule-other\tx"
    pactl = FakePactl(modules=stale)
    canceller(pactl).start()
    unloads = [c for c in pactl.calls if c[0] == "unload-module"]
    assert unloads == [["unload-module", "7"]]
    assert pactl.calls.index(unloads[0]) < pactl.calls.index(next(c for c in pactl.calls if c[0] == "load-module"))


def test_start_waits_for_the_virtual_devices_to_appear():
    pactl = FakePactl(appear_after=3)
    canceller(pactl).start()
    assert pactl.listings > 3


def test_start_gives_up_and_cleans_up_when_the_devices_never_appear():
    pactl = FakePactl(appear_after=10**6)
    ec = canceller(pactl)
    with pytest.raises(EchoCancelError, match="did not appear"):
        ec.start()
    assert ["unload-module", "42"] in pactl.calls


def test_a_missing_pactl_gives_a_helpful_error():
    with pytest.raises(EchoCancelError, match="pactl"):
        canceller(FakePactl(missing=True)).start()


def test_a_failed_load_reports_the_reason():
    with pytest.raises(EchoCancelError, match="boom"):
        canceller(FakePactl(fail_on="load-module")).start()


def test_the_session_does_nothing_when_echo_cancellation_is_off():
    with echo_session(AudioConfig(echo_cancel=False)) as echo:
        assert echo is None


def test_target_node_sets_the_variable_only_while_the_block_runs(monkeypatch):
    monkeypatch.delenv("PIPEWIRE_NODE", raising=False)
    with target_node("voice_ec_source"):
        assert os.environ["PIPEWIRE_NODE"] == "voice_ec_source"
    assert "PIPEWIRE_NODE" not in os.environ


def test_target_node_restores_a_previous_value(monkeypatch):
    monkeypatch.setenv("PIPEWIRE_NODE", "other")
    with target_node("voice_ec_sink"):
        assert os.environ["PIPEWIRE_NODE"] == "voice_ec_sink"
    assert os.environ["PIPEWIRE_NODE"] == "other"


def test_target_node_without_a_node_changes_nothing(monkeypatch):
    monkeypatch.setenv("PIPEWIRE_NODE", "other")
    with target_node(None):
        assert os.environ["PIPEWIRE_NODE"] == "other"
