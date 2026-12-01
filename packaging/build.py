import os
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "src" / "voice" / "app"
NAME = "LanguagePractice"
COLLECT = [
    "pysilero_vad", "kokoro_onnx", "espeakng_loader", "faster_whisper", "ctranslate2",
    "onnxruntime", "pywebrtc_audio", "webview", "sounddevice",
]
EXCLUDE = ["piper", "pyarrow", "pytest", "tkinter"]


def data(source: Path, target: str) -> str:
    return f"{source}{os.pathsep}{target}"


def main() -> None:
    args = [
        str(ROOT / "packaging" / "entry.py"),
        "--noconfirm", "--clean", "--windowed", "--onedir",
        "--name", NAME,
        "--paths", str(ROOT / "src"),
        "--add-data", data(APP / "index.html", "voice/app"),
        "--add-data", data(APP / "default_config.toml", "voice/app"),
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
    ]
    for package in COLLECT:
        args += ["--collect-all", package]
    for module in EXCLUDE:
        args += ["--exclude-module", module]
    if sys.platform.startswith("linux"):
        args += ["--hidden-import", "webview.platforms.qt", "--hidden-import", "qtpy"]
    PyInstaller.__main__.run(args)


if __name__ == "__main__":
    main()
