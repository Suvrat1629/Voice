import sys

from voice.audio.segmenter import (
    BackchannelCue,
    PauseCancelled,
    PauseDetected,
    SpeechStart,
    UtteranceEnd,
)

CLEAR_LINE = "\r\x1b[2K"
DIM = "\x1b[2m"
RESET = "\x1b[0m"


class StatusLine:
    def __init__(self, stream=None, enabled: bool | None = None) -> None:
        self._out = stream or sys.stdout
        self._enabled = self._out.isatty() if enabled is None else enabled
        self._shown = False

    def set(self, text: str) -> None:
        if self._enabled:
            self._out.write(f"{CLEAR_LINE}{DIM}{text}{RESET}")
            self._out.flush()
            self._shown = True

    def clear(self) -> None:
        if self._enabled and self._shown:
            self._out.write(CLEAR_LINE)
            self._out.flush()
            self._shown = False


def status_for(event: object) -> str | None:
    if isinstance(event, (SpeechStart, PauseCancelled)):
        return "hearing you..."
    if isinstance(event, PauseDetected):
        return f"pause {event.silence_ms / 1000:.1f} s..."
    if isinstance(event, BackchannelCue):
        return "mm-hmm"
    if isinstance(event, UtteranceEnd):
        return "thinking..."
    return None


def timing_text(result) -> str:
    parts = [f"turn ended after {result.turn_wait_ms / 1000:.2f} s of silence"]
    if result.first_audio_s is not None:
        parts.append(f"first sound {result.first_audio_s:.2f} s later")
    return f"({', '.join(parts)})"


def timing_line(result) -> str:
    return f"{DIM}{timing_text(result)}{RESET}"
