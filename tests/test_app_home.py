from pathlib import Path

from voice.app import home


def test_the_data_folder_follows_each_systems_convention(tmp_path):
    assert home.user_home("darwin", {}, tmp_path) == tmp_path / "Library/Application Support/LanguagePractice"
    assert home.user_home("win32", {"APPDATA": str(tmp_path / "Roaming")}, tmp_path) == tmp_path / "Roaming/LanguagePractice"
    assert home.user_home("linux", {}, tmp_path) == tmp_path / ".local/share/LanguagePractice"
    assert home.user_home("linux", {"XDG_DATA_HOME": str(tmp_path / "x")}, tmp_path) == tmp_path / "x/LanguagePractice"


def test_the_first_run_creates_the_folder_with_a_config_and_moves_into_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "data"

    config = home.enter_user_home(target)

    assert config == target / "config.toml"
    assert "[audio]" in config.read_text()
    assert Path.cwd() == target


def test_a_config_the_user_edited_is_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text("[audio]\n")

    home.enter_user_home(tmp_path)

    assert (tmp_path / "config.toml").read_text() == "[audio]\n"
