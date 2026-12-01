import os
import shutil
import sys
from importlib import resources
from pathlib import Path

APP_DIR = "LanguagePractice"
DEFAULT_CONFIG = "default_config.toml"


def user_home(platform: str = sys.platform, env=os.environ, home: Path | None = None) -> Path:
    home = home or Path.home()
    if platform == "darwin":
        return home / "Library" / "Application Support" / APP_DIR
    if platform.startswith("win"):
        return Path(env.get("APPDATA") or home / "AppData" / "Roaming") / APP_DIR
    return Path(env.get("XDG_DATA_HOME") or home / ".local" / "share") / APP_DIR


def enter_user_home(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    config = path / "config.toml"
    if not config.exists():
        default = resources.files("voice.app").joinpath(DEFAULT_CONFIG)
        with resources.as_file(default) as source:
            shutil.copyfile(source, config)
    os.chdir(path)
    return config
