import threading
from types import SimpleNamespace

from voice.app.api import AppApi
from voice.config import load_config
from voice.errors import ConfigError


def result(user="hello", bot="Hi there!", interrupted=False):
    return SimpleNamespace(
        user_text=user, reply_text=bot, interrupted=interrupted, turn_wait_ms=700,
        llm_first_token_s=0.2, first_audio_s=1.0,
    )


class FakeSession:
    muted = None

    def set_muted(self, muted):
        FakeSession.muted = muted

    def __init__(self, cfg, pipeline, on_status, on_turn, turns=None):
        self.on_status, self.on_turn = on_status, on_turn
        self.conversation = SimpleNamespace(messages=[{"role": "user", "content": "I go home"}])
        self.stopped = threading.Event()

    def run(self):
        self.on_status("listening...")
        self.on_turn(result())
        self.stopped.wait(5)

    def stop(self):
        self.stopped.set()


class FakePipeline:
    loaded = 0

    def load(self):
        FakePipeline.loaded += 1


def make(report=lambda llm_cfg, sentences: "Past tense x1", build=lambda cfg: FakePipeline(), session_cls=FakeSession):
    events = []
    api = AppApi(load_config(None), build=build, session_cls=session_cls, report=report)
    api.attach(lambda kind, data: events.append((kind, data)))
    return api, events


def run_until_stopped(api, wait_for):
    api.start()
    assert wait_for.wait(5)
    api.stop()
    api.wait(5)


def test_a_session_reports_state_status_turns_and_feedback():
    FakePipeline.loaded = 0
    api, events = make()
    turn_seen = threading.Event()
    api.attach(lambda kind, data: (events.append((kind, data)), kind == "turn" and turn_seen.set()))
    run_until_stopped(api, turn_seen)

    states = [d for k, d in events if k == "state"]
    assert states[:2] == ["loading", "running"]
    assert ("status", "listening...") in events
    turn = next(d for k, d in events if k == "turn")
    assert turn["user"] == "hello" and turn["bot"] == "Hi there!" and turn["interrupted"] is False
    assert turn["detail"]
    assert ("state", "reviewing") in events
    assert ("feedback", "Past tense x1") in events
    assert events[-1] == ("state", "idle")


def test_the_models_are_loaded_only_once_across_sessions():
    FakePipeline.loaded = 0
    api, events = make()
    for _ in range(2):
        seen = threading.Event()
        api.attach(lambda kind, data, seen=seen: (events.append((kind, data)), kind == "turn" and seen.set()))
        run_until_stopped(api, seen)
    assert FakePipeline.loaded == 1


def test_starting_twice_does_not_start_a_second_session():
    api, events = make()
    seen = threading.Event()
    api.attach(lambda kind, data: (events.append((kind, data)), kind == "turn" and seen.set()))
    api.start()
    api.start()
    assert seen.wait(5)
    api.stop()
    api.wait(5)
    assert [k for k, d in events if (k, d) == ("state", "running")] == ["state"]


def test_a_config_error_is_shown_and_the_app_returns_to_idle():
    def broken(cfg):
        raise ConfigError("Kokoro file not found")

    api, events = make(build=broken)
    api.start()
    api.wait(5)
    assert ("error", "Kokoro file not found") in events
    assert events[-1] == ("state", "idle")


def test_an_unexpected_error_gives_a_friendly_message():
    def broken(cfg):
        raise RuntimeError("boom")

    api, events = make(build=broken)
    api.start()
    api.wait(5)
    message = next(d for k, d in events if k == "error")
    assert "boom" not in message and "went wrong" in message


def test_no_feedback_is_requested_when_the_learner_said_nothing():
    class Quiet(FakeSession):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.conversation = SimpleNamespace(messages=[])

        def run(self):
            pass

    api, events = make(session_cls=Quiet, report=lambda c, s: (_ for _ in ()).throw(AssertionError("called")))
    api.start()
    api.wait(5)
    assert not any(k in ("feedback",) for k, _ in events)
    assert ("state", "reviewing") not in events


def test_stopping_while_the_models_load_does_not_start_a_session():
    release = threading.Event()
    started = []

    class Slow:
        def load(self):
            release.wait(5)

    api, events = make(build=lambda cfg: Slow(), session_cls=lambda *a, **k: started.append(1))
    api.start()
    api.stop()
    release.set()
    api.wait(5)
    assert started == []
    assert events[-1] == ("state", "idle")


def test_settings_tell_the_page_whether_echo_cancellation_is_on():
    import dataclasses

    cfg = load_config(None)
    on = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, echo_cancel=True))
    off = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, echo_cancel=False))
    assert AppApi(off).settings() == {"echo_cancel": False}
    assert AppApi(on).settings() == {"echo_cancel": True}


def test_muting_reaches_the_running_session_and_the_page():
    api, events = make()
    turn_seen = threading.Event()
    api.attach(lambda kind, data: (events.append((kind, data)), kind == "turn" and turn_seen.set()))
    api.start()
    assert turn_seen.wait(5)
    api.set_muted(True)
    assert FakeSession.muted is True
    assert events[-1] == ("muted", True)
    api.set_muted(False)
    assert FakeSession.muted is False
    api.stop()
    api.wait(5)


def test_each_new_session_starts_unmuted():
    api, events = make()
    api.set_muted(True)
    seen = threading.Event()
    api.attach(lambda kind, data: (events.append((kind, data)), kind == "turn" and seen.set()))
    run_until_stopped(api, seen)
    assert ("muted", False) in events


def make_with_config(tmp_path, monkeypatch, verify=lambda llm, key: None):
    config = tmp_path / "config.toml"
    config.write_text("[llm]\nprovider = \"openai-compatible\"\nbase_url = \"https://api.groq.com/openai/v1\"\nmodel = \"m\"\napi_key_env = \"GROQ_API_KEY\"\n")
    cfg = load_config(None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("voice.app.api.models_ready", lambda c: True)
    api = AppApi(cfg, build=lambda c: FakePipeline(), session_cls=FakeSession, config_path=config, verify=verify)
    return api, config


def test_setup_status_reports_a_missing_key(monkeypatch, tmp_path):
    api, _ = make_with_config(tmp_path, monkeypatch)
    assert api.setup_status() == {"models": True, "key": False}


def test_the_provider_list_marks_the_current_one_and_saved_keys(monkeypatch, tmp_path):
    api, _ = make_with_config(tmp_path, monkeypatch)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=abc\n")
    options = api.llm_options()
    assert options["current"] == "groq"
    saved = {p["id"]: p["key_saved"] for p in options["providers"]}
    assert saved == {"groq": False, "gemini": True, "ollama": False}


def test_a_key_that_checks_out_is_saved_with_the_provider(monkeypatch, tmp_path):
    seen = []
    api, config = make_with_config(tmp_path, monkeypatch, verify=lambda llm, key: seen.append((llm.model, key)))
    (tmp_path / ".env").write_text("OTHER=1\nGEMINI_API_KEY=old\n")

    result = api.use_llm("gemini", "  new-key ")

    assert result == {"ok": True, "error": ""}
    assert seen == [("gemini-flash-latest", "new-key")]
    assert (tmp_path / ".env").read_text() == "OTHER=1\nGEMINI_API_KEY=new-key\n"
    assert 'api_key_env = "GEMINI_API_KEY"' in config.read_text()
    assert api.llm_options()["current"] == "gemini"


def test_a_key_that_fails_the_check_is_not_saved(monkeypatch, tmp_path):
    api, config = make_with_config(tmp_path, monkeypatch, verify=lambda llm, key: "Groq rejected that key.")
    before = config.read_text()

    result = api.use_llm("groq", "bad")

    assert result == {"ok": False, "error": "Groq rejected that key."}
    assert not (tmp_path / ".env").exists()
    assert config.read_text() == before
    assert api.llm_options()["current"] == "groq"


def test_a_blank_key_reuses_the_saved_one_and_a_missing_one_is_refused(monkeypatch, tmp_path):
    seen = []
    api, _ = make_with_config(tmp_path, monkeypatch, verify=lambda llm, key: seen.append(key))
    assert api.use_llm("groq", "  ")["error"] == "Paste your key first."
    (tmp_path / ".env").write_text("GROQ_API_KEY=saved\n")
    assert api.use_llm("groq", "")["ok"] is True
    assert seen == ["saved"]


def test_the_local_model_needs_no_key_and_is_checked_without_one(monkeypatch, tmp_path):
    seen = []
    api, config = make_with_config(tmp_path, monkeypatch, verify=lambda llm, key: seen.append((llm.provider, key)))
    assert api.use_llm("ollama")["ok"] is True
    assert seen == [("ollama", "")]
    assert 'provider = "ollama"' in config.read_text()
    assert api.setup_status()["key"] is True


def test_the_provider_cannot_change_during_a_conversation(monkeypatch, tmp_path):
    api, _ = make_with_config(tmp_path, monkeypatch)
    started = threading.Event()
    api.attach(lambda kind, data: kind == "turn" and started.set())
    api.start()
    assert started.wait(5)
    assert "Stop the conversation" in api.use_llm("groq", "k")["error"]
    api.stop()
    api.wait(5)


def test_an_unknown_provider_is_refused(monkeypatch, tmp_path):
    api, _ = make_with_config(tmp_path, monkeypatch)
    assert api.use_llm("nope", "k")["ok"] is False


def test_changing_the_provider_swaps_the_llm_of_the_loaded_pipeline(monkeypatch, tmp_path):
    api, _ = make_with_config(tmp_path, monkeypatch)
    pipeline = FakePipeline()
    pipeline.llm = None
    api._pipeline = pipeline
    monkeypatch.setattr("voice.app.api.create_llm", lambda llm: ("llm", llm.model))
    api.use_llm("gemini", "k")
    assert pipeline.llm == ("llm", "gemini-flash-latest")


def test_the_model_download_reports_progress_and_the_result(monkeypatch):
    def fake_run(cfg, smart_turn, piper, out):
        out("Kokoro voice model: downloading...")
        return 0

    monkeypatch.setattr("voice.app.api.download_models", fake_run)
    done = threading.Event()
    api, events = make()
    api.attach(lambda kind, data: (events.append((kind, data)), kind == "setup_done" and done.set()))

    api.download_models()

    assert done.wait(5)
    assert events == [("setup", "Kokoro voice model: downloading..."), ("setup_done", True)]
