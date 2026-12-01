import dataclasses
import logging
import os
import threading
from pathlib import Path
from collections.abc import Callable

from voice.agent import TurnResult
from voice.app import llm_settings
from voice.audio.aec import EchoCancelError
from voice.chat_session import ChatSession
from voice.cli.setup import models_ready, run as download_models
from voice.config import Config
from voice.errors import ConfigError
from voice.feedback import session_report
from voice.pipeline import build_pipeline
from voice.stages.llm import create_llm
from voice.ui import timing_text

logger = logging.getLogger(__name__)


class AppApi:
    def __init__(
        self,
        cfg: Config,
        build=build_pipeline,
        session_cls=ChatSession,
        report=session_report,
        config_path: Path = Path("config.toml"),
        verify=llm_settings.verify,
    ) -> None:
        self._cfg = cfg
        self._build = build
        self._session_cls = session_cls
        self._report = report
        self._config_path = config_path
        self._verify = verify
        self._pipeline = None
        self._session = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._muted = False
        self._lock = threading.Lock()
        self._emit: Callable[[str, object], None] = lambda kind, data: None

    def attach(self, emit: Callable[[str, object], None]) -> None:
        self._emit = emit

    def settings(self) -> dict:
        return {"echo_cancel": self._cfg.audio.echo_cancel}

    def setup_status(self) -> dict:
        llm = self._cfg.llm
        return {
            "models": models_ready(self._cfg),
            "key": not llm_settings.needs_key(llm) or self._stored_key(llm.api_key_env) is not None,
        }

    def llm_options(self) -> dict:
        providers = []
        for preset_id, preset in llm_settings.PRESETS.items():
            key_name = preset.values.get("api_key_env", "")
            providers.append(
                {
                    "id": preset_id,
                    "name": preset.name,
                    "needs_key": preset.needs_key,
                    "help": llm_settings.preset_help(preset_id, self._cfg.llm),
                    "key_saved": bool(key_name) and self._stored_key(key_name) is not None,
                }
            )
        return {"providers": providers, "current": llm_settings.current_preset(self._cfg.llm)}

    def use_llm(self, preset_id: str, key: str = "") -> dict:
        if self._thread is not None and self._thread.is_alive():
            return {"ok": False, "error": "Stop the conversation before changing the provider."}
        if preset_id not in llm_settings.PRESETS:
            return {"ok": False, "error": "Choose a provider."}
        preset = llm_settings.PRESETS[preset_id]
        llm = llm_settings.apply_preset(self._cfg.llm, preset_id)
        key_name = preset.values.get("api_key_env", "")
        key = (key or "").strip() or (self._stored_key(key_name) if preset.needs_key else None) or ""
        if preset.needs_key and not key:
            return {"ok": False, "error": "Paste your key first."}
        error = self._verify(llm, key)
        if error:
            return {"ok": False, "error": error}
        if preset.needs_key:
            self._save_key(key_name, key)
        llm_settings.write_config(self._config_path, preset.values)
        self._cfg = dataclasses.replace(self._cfg, llm=llm)
        if self._pipeline is not None:
            self._pipeline.llm = create_llm(llm)
        return {"ok": True, "error": ""}

    def download_models(self) -> None:
        threading.Thread(target=self._download, daemon=True).start()

    def _download(self) -> None:
        failed = download_models(self._cfg, True, False, out=lambda text: self._emit("setup", text))
        self._emit("setup_done", failed == 0)

    @staticmethod
    def _stored_key(name: str) -> str | None:
        if os.environ.get(name):
            return os.environ[name]
        env_file = Path(".env")
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith(f"{name}=") and line.split("=", 1)[1].strip():
                    return line.split("=", 1)[1].strip()
        return None

    @staticmethod
    def _save_key(name: str, key: str) -> None:
        os.environ[name] = key
        env_file = Path(".env")
        lines = env_file.read_text().splitlines() if env_file.exists() else []
        lines = [line for line in lines if not line.startswith(f"{name}=")]
        env_file.write_text("\n".join([*lines, f"{name}={key}"]) + "\n")

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._cancel.clear()
            self._muted = False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        session = self._session
        if session is not None:
            session.set_muted(self._muted)
        self._emit("muted", self._muted)

    def stop(self) -> None:
        self._cancel.set()
        session = self._session
        if session is not None:
            session.stop()

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _on_turn(self, result: TurnResult) -> None:
        self._emit(
            "turn",
            {
                "user": result.user_text,
                "bot": result.reply_text,
                "interrupted": result.interrupted,
                "detail": timing_text(result),
            },
        )

    def _run(self) -> None:
        try:
            if self._pipeline is None:
                self._emit("state", "loading")
                pipeline = self._build(self._cfg)
                pipeline.load()
                self._pipeline = pipeline
            if self._cancel.is_set():
                return
            session = self._session_cls(
                self._cfg,
                self._pipeline,
                on_status=lambda text: self._emit("status", text),
                on_turn=self._on_turn,
            )
            self._session = session
            self._emit("muted", False)
            self._emit("state", "running")
            session.run()
            self._review(session)
        except (ConfigError, EchoCancelError) as error:
            self._emit("error", str(error))
        except Exception:
            logger.exception("The session failed")
            self._emit("error", "Something went wrong. See logs/voice.log for details.")
        finally:
            self._session = None
            self._emit("state", "idle")

    def _review(self, session) -> None:
        conversation = session.conversation
        sentences = [m["content"] for m in conversation.messages if m["role"] == "user"] if conversation else []
        if not sentences:
            return
        self._emit("state", "reviewing")
        text = self._report(self._cfg.llm, sentences)
        if text:
            self._emit("feedback", text)
