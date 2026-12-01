import argparse
import dataclasses
import json
import os
import sys
from importlib import resources
from pathlib import Path

from voice.app.api import AppApi
from voice.app.home import enter_user_home, user_home
from voice.config import DEFAULT_CONFIG_PATH, load_config
from voice.log import setup_logging

TITLE = "Language Practice"
SOFTWARE_RENDERING = "--disable-gpu"


def page_url() -> str:
    return str(resources.files("voice.app").joinpath("index.html"))


def configure_rendering(env: dict, platform: str = sys.platform) -> None:
    if not platform.startswith("linux"):
        return
    if "QT_QPA_PLATFORM" not in env and env.get("DISPLAY"):
        env["QT_QPA_PLATFORM"] = "xcb"
    flags = env.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if SOFTWARE_RENDERING not in flags.split():
        env["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{flags} {SOFTWARE_RENDERING}".strip()


def make_emit(window):
    def emit(kind: str, data) -> None:
        window.evaluate_js(f"window.onEvent({json.dumps({'kind': kind, 'data': data})})")

    return emit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open the practice window.")
    parser.add_argument("--config", default=None, help="Path to config.toml")
    parser.add_argument(
        "--echo-cancel", action="store_true", help="Cancel the bot's own voice from the microphone"
    )
    args = parser.parse_args(argv)

    configure_rendering(os.environ)
    try:
        import webview
    except ImportError:
        raise SystemExit("The window needs pywebview. Install it with: uv sync --group app")

    if getattr(sys, "frozen", False) and args.config is None:
        args.config = enter_user_home(user_home())
    cfg = load_config(args.config)
    if args.echo_cancel:
        cfg = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, echo_cancel=True))
    setup_logging(cfg.logging)
    api = AppApi(cfg, config_path=Path(args.config) if args.config else DEFAULT_CONFIG_PATH)
    window = webview.create_window(TITLE, page_url(), js_api=api, width=520, height=760, min_size=(380, 520))
    api.attach(make_emit(window))
    window.events.closing += lambda: api.stop()
    webview.start(gui="qt" if sys.platform.startswith("linux") else None)
    api.wait(10)


if __name__ == "__main__":
    main()
