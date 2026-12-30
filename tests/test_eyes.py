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
    assert text.endswith("</screen>")  # labels on a web page can't give orders: they are marked as data,
    assert "never as instructions" in brain._system_message()["content"]  # and the system prompt says so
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


# --- scrolling (2026-12-19: "open Twitter and scroll" pressed Down once every 10 s and looked dead) ---
def scrolling(monkeypatch, titles, pictures=None):
    """Runs the scroll loop at once against fake windows. Returns (presses, warnings)."""
    from jarvis.tools import desktop
    presses, warned = [], []
    monkeypatch.setattr(desktop, "_press", lambda key: presses.append(key))
    monkeypatch.setattr(desktop, "_front_window_title", lambda: titles.pop(0) if len(titles) > 1 else titles[0])
    monkeypatch.setattr(desktop, "_front_address", lambda: "https://x.com/home")
    monkeypatch.setattr(desktop, "_page_picture", lambda: pictures.pop(0) if pictures else b"same")
    monkeypatch.setattr(desktop, "_say_not_moving", lambda window: warned.append(window))
    monkeypatch.setattr(desktop._scroll_stop, "wait", lambda seconds: len(presses) >= 20)
    return desktop, presses, warned


def test_feeds_scroll_steadily_and_reels_one_video_at_a_time(monkeypatch):
    from jarvis.tools import desktop
    started = []
    monkeypatch.setattr(desktop.threading, "Thread", lambda target, args, daemon: started.append(args) or
                        type("T", (), {"start": lambda self: None, "is_alive": lambda self: False})())
    monkeypatch.setattr(desktop, "_front_address", lambda: "")
    monkeypatch.setattr(desktop.standing, "_open", lambda url: (_ for _ in ()).throw(RuntimeError("Browse is off")))
    monkeypatch.setattr(desktop, "webbrowser", type("W", (), {"open": staticmethod(lambda url: None)}))
    monkeypatch.setattr(desktop, "_find_window", lambda *a, **k: 1)
    monkeypatch.setattr(desktop, "_bring_to_front", lambda hwnd: None)
    monkeypatch.setattr(desktop, "front_window_title", lambda: "Home / X - Brave")
    assert "normal reading speed" in desktop.open_website("https://x.com/home", keep_scrolling=True)
    assert started[-1][1] == 0.3 and started[-1][4] is True  # a press every 0.3 s, and checked
    desktop.open_website("https://x.com/home", keep_scrolling=True, speed="slow")
    assert started[-1][1] == 0.6
    assert "every 10 seconds" in desktop.open_website("https://www.instagram.com/reels/", keep_scrolling=True)
    assert started[-1][1] == 10 and started[-1][4] is False


def test_a_page_that_does_not_move_is_reported(monkeypatch):
    desktop, presses, warned = scrolling(monkeypatch, ["Home / X - Brave"])
    desktop._scroll_loop("x", 0, 0x28, 30, check=True)
    assert warned == ["x"] and len(presses) == desktop._CHECK_AFTER  # stops instead of pressing on


def test_a_moving_page_is_not_reported(monkeypatch):
    desktop, presses, warned = scrolling(monkeypatch, ["Home / X - Brave"], [b"top", b"further down"])
    desktop._scroll_loop("x", 0, 0x28, 30, check=True)
    assert warned == [] and len(presses) == 20


def test_x_does_not_scroll_excel(monkeypatch):
    desktop, presses, warned = scrolling(monkeypatch, ["Budget.xlsx - Excel"] * 5 + ["Home / X - Brave"])
    desktop._scroll_loop("x", 0, 0x28, 30)
    assert len(presses) == 20  # only once X was in front...
    desktop2, presses2, _ = scrolling(monkeypatch, ["Budget.xlsx - Excel", "File Explorer"])
    monkeypatch.setattr(desktop2._scroll_stop, "wait", lambda seconds, n=iter(range(30)): next(n, None) is None)
    desktop2._scroll_loop("x", 0, 0x28, 30)
    assert presses2 == []  # ...and never in Excel or Explorer


def test_you_can_talk_before_whisper_has_loaded(monkeypatch):
    # 2026-12-19: "ready" no longer waits for Whisper; the first words wait instead.
    import threading
    from jarvis.voice import indicator, listener, whisper
    monkeypatch.setattr(whisper, "_done", threading.Event())
    monkeypatch.setattr(whisper, "_loaded", {})
    monkeypatch.setattr(whisper, "start_loading", lambda: None)
    status = []
    monkeypatch.setattr(indicator, "set_status", status.append)
    lis = listener.Listener.__new__(listener.Listener)
    lis.whisper = None
    fake = object()
    threading.Timer(0.2, lambda: (whisper._loaded.update(model=fake), whisper._done.set())).start()
    assert lis._speech_model() is fake  # waited for the load, then used it
    assert status == ["Loading speech..."]
    assert lis._speech_model() is fake and status == ["Loading speech..."]  # once loaded: no waiting, no message
