from voice.app.main import SOFTWARE_RENDERING, configure_rendering, make_emit, page_url


def test_linux_with_x_uses_xwayland_and_software_rendering():
    env = {"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"}
    configure_rendering(env, "linux")
    assert env["QT_QPA_PLATFORM"] == "xcb"
    assert SOFTWARE_RENDERING in env["QTWEBENGINE_CHROMIUM_FLAGS"].split()


def test_an_explicit_qt_platform_is_respected():
    env = {"DISPLAY": ":0", "QT_QPA_PLATFORM": "offscreen"}
    configure_rendering(env, "linux")
    assert env["QT_QPA_PLATFORM"] == "offscreen"


def test_without_an_x_display_the_platform_is_left_alone():
    env = {}
    configure_rendering(env, "linux")
    assert "QT_QPA_PLATFORM" not in env


def test_existing_chromium_flags_are_kept_and_not_duplicated():
    env = {"QTWEBENGINE_CHROMIUM_FLAGS": "--foo"}
    configure_rendering(env, "linux")
    configure_rendering(env, "linux")
    assert env["QTWEBENGINE_CHROMIUM_FLAGS"] == f"--foo {SOFTWARE_RENDERING}"


def test_other_systems_are_not_touched():
    for platform in ("darwin", "win32"):
        env = {"DISPLAY": ":0"}
        configure_rendering(env, platform)
        assert env == {"DISPLAY": ":0"}


def test_the_page_file_ships_with_the_package():
    from pathlib import Path

    assert Path(page_url()).read_text().startswith("<!doctype html>")


def test_emit_sends_a_json_event_to_the_page():
    calls = []
    window = type("W", (), {"evaluate_js": lambda self, js: calls.append(js)})()
    make_emit(window)("turn", {"user": 'say "hi"\nnow', "bot": "ok"})
    assert calls[0].startswith("window.onEvent(") and "\\n" in calls[0] and '\\"hi\\"' in calls[0]
