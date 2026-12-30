"""The command bar's rows (jarvis/suggest.py)."""

import time

import pytest

from jarvis import history, instant, routines, suggest

TOOLS = {"set_volume", "set_brightness", "media", "open_app", "press_keys", "set_timer", "get_weather", "get_market",
         "arrange_window", "show_desktop", "lock_screen", "scroll", "get_time", "get_date", "answer_now"}
APPS = ["Spotify", "Notepad", "Notepad++", "Word", "WordPad", "Uninstall Spotify", "Microsoft Visual Studio Code Insiders Beta"]


@pytest.fixture(autouse=True)
def parts(monkeypatch):
    apps = {a.lower(): a for a in APPS}
    monkeypatch.setattr(suggest, "_available", TOOLS)
    monkeypatch.setattr(suggest, "_apps", lambda: apps)
    monkeypatch.setattr(suggest, "_recent", (0.0, []))
    monkeypatch.setattr(instant, "known_apps", set(apps))


def titles(text):
    return [r.title for r in suggest.find(text)]


def test_an_app_by_its_first_letters_is_chosen_from_the_start():
    first = suggest.find("spo")[0]
    assert (first.kind, first.title, first.run, first.sure) == ("app", "Spotify", "open Spotify", True)
    assert "Uninstall Spotify" not in titles("spo")
    assert titles("open wor") == ["Word", "WordPad"]


def test_a_sum_is_answered_while_you_type():
    first = suggest.find("18% of 4500")[0]
    assert first.kind == "answer" and first.glance.value == "810"


def test_text_that_already_means_something_is_not_overruled():
    assert instant.match("next", TOOLS)  # skips the song
    assert not any(r.sure for r in suggest.find("next"))


def test_every_row_does_what_it_says_without_the_model():
    for typed in ("vol", "left", "spo", "microsoft vis", "note", "timer", "wea", "nif", "show"):
        rows = [r for r in suggest.find(typed) if r.kind in ("app", "command")]
        assert rows, typed
        for row in rows:
            assert instant.match(row.run, TOOLS), row


def test_routines_come_first_and_history_last():
    routines.save("Spotlight", ["volume 20"])
    history.add("what did spotify announce", "Something.")
    history.add("what did spotify announce", "Something.")  # asked twice: offered once
    assert titles("spot") == ["Spotlight", "Spotify", "what did spotify announce"]


def test_typing_goes_on_when_something_breaks(capsys):
    routines.FILE.write_text("{oops", encoding="utf-8")
    assert suggest.find("spo") == []
    assert "[suggest] nothing offered" in capsys.readouterr().out


def test_a_keystroke_costs_a_few_milliseconds():
    for n in range(2000):
        history.add(f"request number {n} about spotify", "x")
    suggest.find("sp")  # reads the file, once
    start = time.perf_counter()
    for _ in range(20):
        suggest.find("spotify 19")
    assert (time.perf_counter() - start) / 20 < 0.03  # measured: about 2 ms; the limit is loose for a busy machine
