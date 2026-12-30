"""Hold the type key and talk: the words are typed where the cursor is (hotkey.TapWatch, listener._dictate)."""

import types

import pytest

listener = pytest.importorskip("jarvis.voice.listener")

from jarvis.tools import desktop  # noqa: E402
from jarvis.voice.hotkey import TAP_TO_TYPE_SECONDS, TapWatch  # noqa: E402

LATER = TAP_TO_TYPE_SECONDS + 0.1


def test_a_hold_starts_and_ends_a_dictation():
    key = TapWatch(lambda: False, dictation=True)
    key.down(1.0)
    assert key.poll(1.2) == []
    assert key.poll(1.0 + LATER) == ["dictate"]
    assert key.poll(1.0 + 2 * LATER) == []  # once
    assert key.released() == ["send"]
    assert key.released() == []


def test_a_tap_still_opens_the_typing_box():
    key = TapWatch(lambda: False, dictation=True)
    key.down(1.0)
    assert key.poll(1.1) == [] and key.released() == [] and key.up(1.1) is True


def test_a_shortcut_with_the_key_never_types_anything():
    key = TapWatch(lambda: False, dictation=True)
    key.down(1.0)
    assert key.other_key() == [] and key.poll(1.0 + LATER) == []  # Ctrl+C, held long
    key.up(3.0)
    key.down(4.0)
    assert key.poll(4.0 + LATER) == ["dictate"]
    assert key.other_key() == ["cancel"]  # the C came late: it was a shortcut after all
    assert key.released() == []


def test_nothing_starts_while_busy_or_switched_off():
    for key in (TapWatch(lambda: True, dictation=True), TapWatch(lambda: False)):
        key.down(1.0)
        assert key.poll(1.0 + LATER) == []


@pytest.fixture
def dictate(monkeypatch):
    typed, notes = [], []
    monkeypatch.setattr(desktop, "type_text", lambda text: typed.append(text) or f"Typed {len(text)} characters into 'x'.")
    monkeypatch.setattr(desktop, "is_password_box", lambda: False)
    monkeypatch.setattr(desktop, "typing_lands", lambda: True)
    monkeypatch.setattr(listener.laptop, "ducked_volume", __import__("contextlib").nullcontext)
    monkeypatch.setattr(listener.indicator, "set_notice", lambda *a, **k: notes.append(a[0]))
    monkeypatch.setattr(listener.brain, "ask", lambda *a, **k: pytest.fail("dictated words went to the model"))

    def run(words):
        lis = object.__new__(listener.Listener)
        lis._record_held = lambda dictating: words
        lis._dictate()
        return types.SimpleNamespace(typed=typed, notes=notes)
    return run


def test_words_are_typed_without_line_breaks(dictate, capsys):
    done = dictate("Dear Sam,\nsee you at five.")
    assert done.typed == ["Dear Sam, see you at five. "]  # Enter would send a chat message
    assert "Sam" not in capsys.readouterr().out  # never in the log


def test_words_said_to_a_page_without_a_text_field_are_answered(dictate, monkeypatch):
    asked = []
    monkeypatch.setattr(desktop, "typing_lands", lambda: False)
    monkeypatch.setattr(listener.Listener, "converse", lambda self, text, trigger: asked.append((text, trigger)))
    assert dictate("scroll slower please").typed == []
    assert asked == [("scroll slower please", "typed")]


def test_silence_types_nothing(dictate):
    assert dictate(None).typed == []


def test_a_password_box_is_left_alone(dictate, monkeypatch):
    monkeypatch.setattr(desktop, "is_password_box", lambda: True)
    done = dictate("hunter two")
    assert done.typed == [] and done.notes == ["That's a password box"]


@pytest.mark.parametrize("program, takes, lands", [
    ("brave.exe", False, False), ("brave.exe", True, True),
    ("claude.exe", False, True),  # it puts typing in its message box by itself
])
def test_only_a_web_page_can_have_no_place_for_text(monkeypatch, program, takes, lands):
    monkeypatch.setattr(desktop, "_program_name", lambda hwnd: program)
    monkeypatch.setattr(desktop.uia, "focus_takes_text", lambda: takes)
    assert desktop.typing_lands() is lands
