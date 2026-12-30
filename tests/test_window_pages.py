"""
The Jarvis window's pages (jarvis/settings/pages.py): each works from real
files in a temporary folder, and a damaged file is said, never shown as empty.
"""

import json
import re
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from jarvis import history, instant, learn, routines
from jarvis.settings import pages

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """Point every file the pages read at an empty temporary folder."""
    monkeypatch.setattr(history, "FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(routines, "FILE", tmp_path / "routines.json")
    monkeypatch.setattr(routines, "_cached", None)
    monkeypatch.setattr(pages, "REMINDERS", tmp_path / "reminders.json")
    monkeypatch.setattr(pages, "TIMING", tmp_path / "timing.jsonl")
    monkeypatch.setattr(pages, "PAGE_FILE", tmp_path / "window.page")
    # learned.json is already redirected by conftest.py
    return tmp_path


def test_home_with_nothing_yet_shows_nothing_and_no_numbers():
    assert pages.home() == {"upcoming": [], "upcoming_error": "", "week": None, "week_error": "",
                            "recent": [], "recent_error": ""}


def test_home_lists_waiting_reminders_soonest_first(folder):
    items = [{"id": 1, "kind": "alarm", "message": "Up", "done": False, "due": "2030-01-02T07:00:00+05:30"},
             {"id": 2, "kind": "timer", "message": "Tea", "done": False, "due": "2030-01-01T07:00:00+05:30"},
             {"id": 3, "kind": "timer", "message": "Old", "done": True, "due": "2020-01-01T07:00:00+05:30"}]
    pages.REMINDERS.write_text(json.dumps(items), encoding="utf-8")
    upcoming = pages.home()["upcoming"]
    assert [i["id"] for i in upcoming] == [2, 1]
    assert upcoming[0]["at"] == datetime.fromisoformat("2030-01-01T07:00:00+05:30").timestamp()


def test_week_counts_seven_days_the_local_share_and_the_median():
    today = date(2026, 12, 30)

    def line(days_ago, path, rounds, ms):
        return json.dumps({"at": f"{today - timedelta(days=days_ago)}T10:00:00", "path": path, "rounds": rounds,
                           "ms": ms, "error": None})

    pages.TIMING.write_text("\n".join([
        line(0, "instant", 0, {"first_text": 200, "done": 900}),
        line(1, "instant", 1, {"done": 3000}),  # fell back to the model: not "without the model"
        line(6, "model", 2, {"first_audio": 1200, "done": 4000}),
        line(7, "instant", 0, {"done": 1}),  # too old
        "not json",
    ]) + "\n", encoding="utf-8")
    week = pages.home(today)["week"]
    assert week["total"] == 3
    assert week["local_share"] == pytest.approx(1 / 3)
    assert week["median_ms"] == 1200
    assert [d["count"] for d in week["days"]] == [1, 0, 0, 0, 0, 1, 1]
    assert "1 unreadable" in pages.home(today)["week_error"]


def test_damaged_files_are_said(folder):
    pages.REMINDERS.write_text("{", encoding="utf-8")
    routines.FILE.write_text("{", encoding="utf-8")
    learn.FILE.write_text("{", encoding="utf-8")
    history.FILE.write_bytes(b"\xff\xfe\x00broken")
    assert "reminders.json" in pages.home()["upcoming_error"]
    assert "History" in pages.history()["error"]
    assert "routines.json" in pages.routines_list()["error"]
    assert "can't be read" in pages.shortcuts()["error"]
    saved = pages.routine_save("Work", ["open notepad"])
    assert not saved["ok"] and "routines.json" in saved["error"]
    assert routines.FILE.read_text(encoding="utf-8") == "{"  # never overwritten


def test_history_pages_through_searches_deletes_and_clears():
    ids = [history.add(f"request {n}", "done")["id"] for n in range(5)]
    first = pages.history(limit=2)
    assert [e["text"] for e in first["items"]] == ["request 4", "request 3"] and first["more"]
    rest = pages.history(before_id=first["items"][-1]["id"], limit=10)
    assert [e["text"] for e in rest["items"]] == ["request 2", "request 1", "request 0"] and not rest["more"]
    assert [e["text"] for e in pages.history("request 2")["items"]] == ["request 2"]
    pages.delete_history(ids[4])
    assert pages.history(before_id=ids[4])["gone"]
    assert len(pages.history()["items"]) == 4
    pages.clear_history()
    assert pages.history()["items"] == []


def test_routines_save_check_and_remove():
    assert pages.routine_check("", ["open notepad"]) == "Give the routine a name."
    assert pages.routine_check("Work", ["  "]) == "A routine needs at least one step."
    assert pages.routine_check("Work", ["open notepad"]) == ""
    assert not routines.FILE.exists()  # checking never writes
    saved = pages.routine_save("Work", ["open notepad"], ["focus"])
    assert saved["ok"]
    assert "already starts Work" in pages.routine_save("Focus", ["mute"])["error"]
    assert pages.routine_check("Work", ["mute"], [], saved["id"]) == ""  # editing itself is fine
    assert [r["name"] for r in pages.routines_list()["items"]] == ["Work"]
    pages.routine_remove(saved["id"])
    assert pages.routines_list()["items"] == []


def test_every_built_in_phrase_shown_really_is_instant():
    everything = {"set_volume", "set_brightness", "media", "press_keys", "scroll", "stop_autoscroll", "get_time", "get_date", "time_left",
                      "arrange_window", "show_desktop", "restore_windows", "undo_arrange", "get_weather", "get_market",
                      "answer_now", "convert_currency", "list_routines",
                  "battery", "learned_shortcuts", "forget_shortcut", "lock_screen", "set_timer", "open_website",
                  "open_app", "play_youtube"}
    for topic in pages.shortcuts()["builtin"]:
        for row in topic["rows"]:
            for phrase in row["say"]:
                again = instant._normalise(phrase) in instant._AGAIN | instant._LITTLE_MORE
                assert again or instant.match(phrase, everything), f"{phrase!r} is not instant"


def test_shortcuts_switches_only_while_jarvis_is_off(monkeypatch):
    learn.FILE.write_text(json.dumps({"rules": [{"tool": "open_website", "arguments": {"url": "https://x.com/home"},
                                                 "example": "open my feed", "wordings": [["open", "feed"]],
                                                 "agreed": 3, "used": 2}], "others": []}), encoding="utf-8")
    monkeypatch.setattr(pages.running, "status", lambda: "ready")
    shown = pages.shortcuts()
    assert not shown["editable"]
    assert shown["learned"][0] == {"n": 0, "example": "open my feed", "action": "Opens x.com/home", "state": "on",
                                   "agreed": 3, "needed": 3, "used": 2, "why": ""}
    with pytest.raises(RuntimeError, match="would undo"):
        pages.set_shortcut(0, "open my feed", False)
    monkeypatch.setattr(pages.running, "status", lambda: "off")
    pages.set_shortcut(0, "open my feed", False)
    assert pages.shortcuts()["learned"][0]["state"] == "off"
    pages.set_shortcut(0, "open my feed", True)
    assert pages.shortcuts()["learned"][0]["state"] == "on"  # your own switch-off keeps its progress
    with pytest.raises(RuntimeError, match="changed"):
        pages.set_shortcut(0, "something else", False)


def test_run_and_cancel_go_to_the_running_jarvis(monkeypatch):
    sent = []
    monkeypatch.setattr(pages.remote, "send", sent.append)
    pages.run("work mode")
    pages.cancel_reminder("4")
    assert sent == ["work mode", "cancel reminder 4"]


def test_page_request_is_taken_once():
    assert pages.take_page_request() == ""
    pages.request_page("history")
    assert pages.take_page_request() == "history"
    assert pages.take_page_request() == ""
    with pytest.raises(ValueError):
        pages.request_page("nowhere")


def test_the_window_never_imports_config():
    """It must open when the settings are broken. A fresh Python, so other tests' imports don't count."""
    code = "import sys, jarvis.settings.__main__; sys.exit('jarvis.config' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_the_page_never_builds_html_from_text():
    page = (ROOT / "jarvis" / "settings" / "window.html").read_text(encoding="utf-8")
    script = page.split('<script type="module">')[1]
    assert not re.search(r"\.(inner|outer)HTML\s*\+?=|insertAdjacentHTML|document\.write", script)
