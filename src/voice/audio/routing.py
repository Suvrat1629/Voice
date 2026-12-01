import logging
import sys

import sounddevice as sd

logger = logging.getLogger(__name__)

PIPEWIRE = "pipewire"


def choose_device(configured, kind: str, platform: str = sys.platform):
    if configured is not None:
        try:
            sd.query_devices(configured, kind)
            return configured
        except (ValueError, sd.PortAudioError):
            logger.warning("No %s device matches %r, using the automatic choice", kind, configured)
    if platform.startswith("linux"):
        names = {d["name"] for d in sd.query_devices() if d[f"max_{kind}_channels"] > 0}
        if PIPEWIRE in names:
            return PIPEWIRE
    return None
