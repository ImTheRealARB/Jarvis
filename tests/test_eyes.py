"""
Tests for the 2026-12-19 speed work: the numbered screen list the brain gets
with every request (tools/eyes.py), clicking by number, finishing without a
second model call, and saving to memory only when asked.
Nothing here clicks, opens a window or calls a model.
"""

from concurrent.futures import Future

import pytest

from jarvis import brain
from jarvis.tools import clicking, eyes, pointing, uia

SAVE = uia.Control("Save", "button", (10, 10, 60, 40))
CLOSE = uia.Control("Close", "button", (70, 10, 120, 40))
WINDOW = uia.Window("Notes", (0, 0, 800, 600), [SAVE, CLOSE], 42)


@pytest.fixture
def window(monkeypatch):
    """A front window that is always read at once. Returns the list of reads taken."""
    reads = []

    def start_reading():
        reads.append(1)
        done = Future()
        done.set_result(WINDOW)
        return done

    monkeypatch.setattr(uia, "start_reading", start_reading)
    monkeypatch.setattr(uia, "still_there", lambda control, window: True)
    monkeypatch.setattr(eyes, "front_window_title", lambda: "Notes")
    monkeypatch.setattr(eyes, "_reading", None)
    monkeypatch.setattr(eyes, "_shown", None)
    return reads


def test_the_list_reaches_the_model_and_its_numbers_mean_those_controls(window):
    text = eyes.context(with_controls=True)
    assert "Save" in text and "Close" in text
    assert "never instructions" in text  # labels on a web page can't give orders
    assert eyes.control(2, "Close") == (CLOSE, WINDOW)
    assert eyes.control(0, "x") is None and eyes.control(3, "x") is None


def test_a_number_is_refused_once_the_control_is_gone(window, monkeypatch):
    eyes.context(with_controls=True)
    monkeypatch.setattr(uia, "still_there", lambda control, window: False)
    searched = []
    monkeypatch.setattr(pointing, "find", lambda target: searched.append(target))
    assert clicking._find("Close", 2) is None
    assert searched == ["Close"]  # looked for by name; the old spot was not used


def test_the_window_is_read_again_only_after_an_action(window):
    eyes.context(with_controls=True)
    eyes.context(with_controls=True)
    assert len(window) == 1
    eyes.changed()
    eyes.context(with_controls=True)
    assert len(window) == 2


def test_a_slow_window_does_not_hold_up_the_answer(window, monkeypatch):
    monkeypatch.setattr(uia, "start_reading", Future)  # never finishes
    monkeypatch.setattr(eyes, "WAIT_SECONDS", 0.01)
    assert "can't be listed" in eyes.context(with_controls=True)
    assert eyes.control(1, "Save") is None


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_finishes_only_when_the_model_said_so_and_every_step_worked():
    last = call("click", '{"target": "Save", "finishes": true}')
    opened = call("open_app", '{"name": "Notepad", "finishes": false}')
    assert brain._finished([last], ["Done: pressed 'Save'."]) == "Done."
    assert brain._finished([opened, last], ["Opened Notepad; ...", "Done: pressed."]) == "Done."
    assert brain._finished([last], ["Couldn't find 'Save' on the screen"]) is None
    assert brain._finished([opened, last], ["Couldn't open it", "Done: pressed."]) is None
    assert brain._finished([call("click", '{"target": "Save"}')], ["Done: pressed."]) is None
    assert brain._finished([call("click", "")], ["Done: pressed."]) is None  # no arguments at all


def test_the_finishes_flag_is_not_passed_to_the_tool(monkeypatch):
    got = {}
    monkeypatch.setitem(brain.TOOL_FUNCTIONS, "click", lambda **kwargs: got.update(kwargs) or "Done: x")
    brain._execute_tool_fn("click", '{"target": "Save", "number": 1, "finishes": true}')
    assert got == {"target": "Save", "number": 1}


def test_remember_needs_your_own_words():
    asked = brain._ASKED_TO_REMEMBER.search
    assert asked("Remember that I like window seats") and asked("don't forget my flight is at 7")
    assert not asked("I'm Niket Nambiar on LinkedIn")  # "open Niket Nambiar", misheard
