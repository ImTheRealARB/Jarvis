"""Files, tabs, page text, the clipboard, closing windows and Settings pages (2026-12-30)."""

import json
import os
import types

import pytest

from jarvis import approval, brain
from jarvis.tools import desktop, files, reading, uia, windows


# --- files --------------------------------------------------------------------------
@pytest.fixture
def home(tmp_path, monkeypatch):
    """Two personal folders with a few files; `opened` lists what was opened."""
    folders = {name: tmp_path / name for name in ("downloads", "documents")}
    for number, path in enumerate(("documents/Old/My Resume 2024.pdf", "documents/Resume.docx", "downloads/invoice.pdf",
                                   "downloads/resume helper.exe", "downloads/node_modules/resume.pdf",
                                   "downloads/newest.pdf")):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x")
        os.utime(file, (1_700_000_000 + number * 86400,) * 2)  # each one a day newer than the last
    opened = []
    monkeypatch.setattr(files, "_folders", lambda: folders)
    monkeypatch.setattr(files.os, "startfile", lambda path: opened.append(os.path.basename(path)), raising=False)
    return types.SimpleNamespace(root=tmp_path, opened=opened)


def test_one_call_finds_and_opens_the_best_match(home):
    answer = files.find_files("resume", kind="document", open_it=True)
    assert home.opened == ["Resume.docx"]  # exactly the word asked for beats a longer name
    assert answer.startswith("Opened Resume.docx.") and "My Resume 2024.pdf" in answer
    assert "node_modules" not in answer


def test_the_latest_pdf_in_downloads(home):
    assert files.find_files("", kind="pdf", folder="downloads", open_it=True).startswith("Opened newest.pdf.")


def test_a_folder_opens_by_name(home):
    assert files.find_files("downloads", kind="folder", open_it=True) == "Opened downloads."
    assert files.find_files("old", kind="folder", open_it=True) == "Opened Old."


def test_programs_are_never_opened(home):
    assert files.find_files("resume helper", open_it=True).startswith("Not opened: ")
    assert files.find_files(str(home.root / "downloads/resume helper.exe"), open_it=True).startswith("Not opened: ")
    assert home.opened == []


def test_only_personal_folders(home):
    outside = home.root / "secret.txt"
    outside.write_text("x")
    for path in (outside, home.root / "downloads" / ".." / "secret.txt"):
        assert files.find_files(str(path), open_it=True).startswith("Not opened: ")
    assert home.opened == []


def test_a_search_cut_short_says_so(home, monkeypatch):
    monkeypatch.setattr(files, "_SEARCH_SECONDS", -1)
    assert "Not every folder was searched" in files.find_files("resume")


# --- tabs ---------------------------------------------------------------------------
@pytest.fixture
def tabs(monkeypatch):
    state = types.SimpleNamespace(open=["Home / X", "Cats - YouTube", "Excel tips", "Dogs - YouTube"], front="Home / X", stuck=False)
    monkeypatch.setattr(reading, "_tabs", lambda: [uia.Tab(t, t == state.front, 7) for t in state.open])

    def select(tab):
        if not state.stuck:
            state.front = tab.title

    monkeypatch.setattr(uia, "select_tab", select)
    monkeypatch.setattr(desktop, "_bring_to_front", lambda hwnd: None)
    monkeypatch.setattr(desktop, "_user32", types.SimpleNamespace(GetForegroundWindow=lambda: 7))
    monkeypatch.setattr(desktop, "front_window_title", lambda: state.front + " - Brave")
    monkeypatch.setattr(desktop, "_send_keys", lambda *keys: state.open.remove(state.front))
    return state


def test_every_matching_tab_closes_and_no_other(tabs):
    assert reading.browser_tabs("close", "youtube") == "Closed 2 tabs."
    assert tabs.open == ["Home / X", "Excel tips"]


def test_a_tab_that_refuses_to_close_is_not_called_closed(tabs, monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr(reading, "time", types.SimpleNamespace(monotonic=lambda: next(clock) / 10, sleep=lambda s: None))
    monkeypatch.setattr(desktop, "_send_keys", lambda *keys: None)  # "Leave site?" is up
    assert reading.browser_tabs("close", "cats").startswith("Closed 0 of 1 tabs.")


def test_two_tabs_with_one_title(tabs):
    tabs.open.append("Home / X")
    assert reading.browser_tabs("close", "home") == "Closed 2 tabs."


def test_words_match_whole(tabs):
    assert reading.browser_tabs("close", "x") == "Closed 1 tab."
    assert "Excel tips" in tabs.open


def test_nothing_closes_when_the_tab_does_not_come_up(tabs, monkeypatch):
    tabs.stuck = True  # Ctrl+W would close the tab you are on
    clock = iter(range(1000))
    monkeypatch.setattr(reading, "time", types.SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None))
    assert reading.browser_tabs("close", "youtube").startswith("Only closed 0 of 2")
    assert len(tabs.open) == 4


def test_no_words_close_nothing(tabs):
    assert reading.browser_tabs("close", " ").startswith("Say which")
    assert "Home / X" in reading.browser_tabs("close", "facebook") and len(tabs.open) == 4


# --- your yes -----------------------------------------------------------------------
def ask(name, **arguments):
    return approval.must_ask(name, json.dumps(arguments), "a web page", None, "", set(), False)


def test_a_web_page_cannot_close_things_by_itself():
    assert 'close every tab with "bank" in its title' in ask("browser_tabs", action="close", words="bank").question
    assert 'close "Word"' in ask("close_window", app="Word").question
    assert ask("browser_tabs", action="list") is None and ask("browser_tabs", action="switch", words="x") is None
    assert ask("browser_tabs") is not None  # no action given: ask


def test_what_you_have_open_counts_as_other_peoples_text():
    new = {"read_window", "read_clipboard", "browser_tabs", "find_files"}
    assert new <= set(approval.OUTSIDE_TEXT) and new <= set(approval.PRIVATE_TEXT)


# --- windows, settings, reading -----------------------------------------------------------
def test_a_program_that_asks_to_save_is_reported(monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr(windows, "_window_for", lambda app: 5)
    monkeypatch.setattr(windows, "_usable", lambda hwnd: True)
    monkeypatch.setattr(windows, "_name", lambda hwnd: "Word")
    monkeypatch.setattr(windows, "time", types.SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None))
    monkeypatch.setattr(desktop, "_bring_to_front", lambda hwnd: None)
    alive = types.SimpleNamespace(PostMessageW=lambda *a: 1, IsWindow=lambda h: True, IsWindowVisible=lambda h: True)
    monkeypatch.setattr(windows, "_user32", alive)
    assert "still open" in windows.close_window("Word")
    alive.IsWindow = lambda h: False
    assert windows.close_window("Word") == "Closed Word."


def test_an_unknown_settings_page_opens_nothing(monkeypatch):
    monkeypatch.setattr(windows.os, "startfile", lambda uri: pytest.fail("opened"), raising=False)
    assert windows.open_windows_settings("format disk").startswith("I don't know")


def test_a_password_manager_is_not_read(monkeypatch):
    monkeypatch.setattr(reading.privacy, "is_private", lambda hwnd: True)
    monkeypatch.setattr(uia, "window_text", lambda *a: pytest.fail("read"))
    assert "password manager" in reading.read_window()


def test_opening_a_file_can_end_the_request():
    call = [{"function": {"name": "find_files", "arguments": '{"name": "cv", "open_it": true, "finishes": true}'}}]
    assert brain._finished(call, ["Opened CV.pdf.\nOther matches:\n..."]) == "Opened CV.pdf."
    assert brain._finished(call, ["Found nothing called 'cv'."]) is None
