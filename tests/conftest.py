"""Applies to every test: the owner's own data (learned phrases, history, routines) is never read or changed by a test."""

import pytest

from jarvis import admin, history, learn, online, remote, routines, words


@pytest.fixture(autouse=True)
def learned_file(tmp_path, monkeypatch):
    """An empty list of learned phrases, in a temporary folder. Tests that need the path take this fixture."""
    file = tmp_path / "learned.json"
    monkeypatch.setattr(learn, "FILE", file)
    for name, value in (("_memory", None), ("_broken", ""), ("_last_used", None)):
        monkeypatch.setattr(learn, name, value)
    return file


@pytest.fixture(autouse=True)
def own_data(tmp_path, monkeypatch):
    """The same for the history, the routines, the taught words and the key other programs use."""
    monkeypatch.setattr(history, "FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(routines, "FILE", tmp_path / "routines.json")
    monkeypatch.setattr(routines, "_cached", None)
    monkeypatch.setattr(words, "FILE", tmp_path / "words.json")
    monkeypatch.setattr(words, "_cached", None)
    monkeypatch.setattr(remote, "KEY_FILE", tmp_path / "remote.key")
    return tmp_path


@pytest.fixture(autouse=True)
def no_administrator(monkeypatch):
    """Whatever window is in front on this laptop, a test never makes Windows ask for administrator rights."""
    monkeypatch.setattr(admin, "above_us", lambda hwnd: False)

    def forbidden(arguments, verb):
        assert verb == "open", "a test tried to start the administrator helper for real"
        return launch(arguments, verb)

    launch = admin._launch
    monkeypatch.setattr(admin, "_launch", forbidden)
    yield
    admin.close()


@pytest.fixture(autouse=True)
def internet(monkeypatch):
    """The internet is always there in a test, whatever the laptop's Wi-Fi does. test_online.py takes it away."""
    monkeypatch.setattr(online, "has_route", lambda: True)
    monkeypatch.setattr(online, "reachable", lambda: True)
    monkeypatch.setattr(online, "_tell", None)
