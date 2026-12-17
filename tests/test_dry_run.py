"""
JARVIS_DRY_RUN: click, type_text and press_keys show the cursor and say what
they would do, but click, type and press nothing. Nothing here touches Windows:
every call that would act is replaced by one that fails the test.
"""

from types import SimpleNamespace

import pytest

from jarvis import config, instant
from jarvis.tools import clicking, desktop


def _forbidden(*args, **kwargs):
    raise AssertionError("a dry run acted for real")


@pytest.fixture
def dry(monkeypatch):
    """Dry run on, real input impossible, the cursor recorded instead of drawn."""
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(desktop, "_user32", SimpleNamespace(SendInput=_forbidden))
    monkeypatch.setattr(desktop, "_front_window_title", lambda: "Untitled - Notepad")
    shown: list = []
    monkeypatch.setattr(clicking, "show_at_focus", shown.append)
    return shown


def test_type_text_shows_the_cursor_and_types_nothing(dry):
    result = desktop.type_text("hello world")
    assert result == "Dry run: would type 'hello world' into 'Untitled - Notepad'. Nothing was typed."
    assert dry == ["Typing"]  # the cursor still went to the field


def test_long_text_is_shortened_in_the_report(dry):
    result = desktop.type_text("x" * 200)
    assert "x" * 57 + "..." in result and "x" * 58 not in result


def test_press_keys_shows_the_cursor_and_presses_nothing(dry):
    assert desktop.press_keys("ctrl+s") == "Dry run: would press ctrl+s in 'Untitled - Notepad'. Nothing was pressed."
    assert dry == ["ctrl+s"]


def test_a_bad_key_name_fails_the_same_way_in_a_dry_run(dry):
    with pytest.raises(ValueError, match="Unknown key"):
        desktop.press_keys("ctrl+banana")


@pytest.fixture
def dry_click(monkeypatch):
    """A found control, and every way of clicking or asking replaced by a failure."""
    monkeypatch.setattr(config, "DRY_RUN", True)
    found = SimpleNamespace(x=400, y=300, label="Send", description="the Send button", control=None)
    monkeypatch.setattr(clicking.pointing, "find", lambda target: found)
    monkeypatch.setattr(clicking.uia, "act", _forbidden)
    monkeypatch.setattr(clicking, "_mouse_click", _forbidden)
    monkeypatch.setattr(clicking.approval, "request", _forbidden)
    points: list = []
    monkeypatch.setattr(clicking.pointer, "point", lambda *a: points.append(a))
    return points


def test_click_points_at_the_control_and_clicks_nothing(dry_click):
    result = clicking.click("Save")
    assert result == "Dry run: would click the Send button. Nothing was clicked."
    assert dry_click == [(400, 300, "Send")]


def test_a_risky_dry_click_says_it_would_ask_but_asks_nothing(dry_click):
    result = clicking.click("Send")  # "send" is a risky word: for real, Jarvis asks first
    assert "would ask the user first" in result and "Nothing was clicked" in result


def test_the_cursor_shows_in_a_dry_run_even_when_action_cursor_is_off(monkeypatch):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "CURSOR_SHOW_ACTIONS", False)
    monkeypatch.setattr(clicking.uia, "focused_box", lambda: (100, 100, 400, 130))
    points: list = []
    monkeypatch.setattr(clicking.pointer, "point", lambda *a: points.append(a))
    clicking.show_at_focus("Typing")
    assert points == [(250, 115, "Typing")]


def test_an_instant_request_in_a_dry_run_says_the_dry_run_line():
    # "next tab" is instant (no model). Its dry-run result isn't "Pressed ...",
    # but it must still be spoken as is, not handed to the model.
    shortcut = instant.match("next tab", {"press_keys"})
    line = "Dry run: would press ctrl+tab in 'Brave'. Nothing was pressed."
    assert shortcut.confirmation(line) == line
