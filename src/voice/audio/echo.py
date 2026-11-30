import logging
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from voice.config import AudioConfig
from voice.errors import ConfigError

logger = logging.getLogger(__name__)

SOURCE = "voice_ec_source"
SINK = "voice_ec_sink"
STARTUP_WAIT_S = 3.0

_env_lock = threading.Lock()


class EchoCancelError(ConfigError):
    pass


@contextmanager
def target_node(node: str | None) -> Iterator[None]:
    if node is None:
        yield
        return
    with _env_lock:
        previous = os.environ.get("PIPEWIRE_NODE")
        os.environ["PIPEWIRE_NODE"] = node
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("PIPEWIRE_NODE", None)
            else:
                os.environ["PIPEWIRE_NODE"] = previous


class EchoCanceller:
    source = SOURCE
    sink = SINK

    def __init__(self, run=subprocess.run, sleep=time.sleep, clock=time.monotonic) -> None:
        self._run = run
        self._sleep = sleep
        self._clock = clock
        self._module: str | None = None

    def _pactl(self, *args: str) -> str:
        try:
            result = self._run(["pactl", *args], capture_output=True, text=True)
        except FileNotFoundError:
            raise EchoCancelError(
                "Echo cancellation needs PipeWire or PulseAudio, but the pactl command was not found"
            ) from None
        if result.returncode != 0:
            raise EchoCancelError(f"pactl {' '.join(args)} failed: {result.stderr.strip()}")
        return result.stdout.strip()

    def _remove_stale_modules(self) -> None:
        for line in self._pactl("list", "short", "modules").splitlines():
            fields = line.split("\t")
            if "module-echo-cancel" in line and f"source_name={SOURCE}" in line:
                self._pactl("unload-module", fields[0])

    def _devices_ready(self) -> bool:
        sources = self._pactl("list", "short", "sources")
        sinks = self._pactl("list", "short", "sinks")
        return SOURCE in sources and SINK in sinks

    def start(self) -> None:
        self._remove_stale_modules()
        source = self._pactl("get-default-source")
        sink = self._pactl("get-default-sink")
        self._module = self._pactl(
            "load-module",
            "module-echo-cancel",
            "aec_method=webrtc",
            f"source_master={source}",
            f"sink_master={sink}",
            f"source_name={SOURCE}",
            f"sink_name={SINK}",
            "use_master_format=1",
        )
        deadline = self._clock() + STARTUP_WAIT_S
        while not self._devices_ready():
            if self._clock() > deadline:
                self.stop()
                raise EchoCancelError("The echo-cancelled microphone and speaker did not appear")
            self._sleep(0.1)
        logger.info("Echo cancellation on, using %s and %s as the real devices", source, sink)

    def stop(self) -> None:
        module, self._module = self._module, None
        if module is None:
            return
        try:
            self._pactl("unload-module", module)
        except EchoCancelError:
            logger.exception("Could not unload the echo cancellation module")


@contextmanager
def echo_session(cfg: AudioConfig) -> Iterator[EchoCanceller | None]:
    if not cfg.echo_cancel:
        yield None
        return
    canceller = EchoCanceller()
    canceller.start()
    try:
        yield canceller
    finally:
        canceller.stop()
