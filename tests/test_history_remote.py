"""What Jarvis keeps (history.py), requests from other programs (remote.py) and the picture cards (glance.py)."""

import json

import pytest

from jarvis import glance, history, remote


def test_history_newest_first_search_remove_clear():
    history.add("open spotify", "Opened.", path="instant", ms=210)
    kept = history.add("what's gold at", "2,400 dollars.")
    assert [e["text"] for e in history.recent()] == ["what's gold at", "open spotify"]
    assert [e["text"] for e in history.recent(query="GOLD dollars")] == ["what's gold at"]
    history.remove(kept["id"])
    assert len(history.recent()) == 1
    history.clear()
    assert history.recent() == []


def test_a_damaged_line_is_skipped_and_said(capsys):
    history.add("one", "1")
    with open(history.FILE, "a", encoding="utf-8") as f:
        f.write('{"text": "hal\n')
    history.add("two", "2")
    assert [e["text"] for e in history.recent()] == ["two", "one"]
    assert "skipped 1 unreadable" in capsys.readouterr().out


def test_history_does_not_grow_for_ever(monkeypatch):
    monkeypatch.setattr(history, "MAX_LINES", 5)
    monkeypatch.setattr(history, "_TRIM_AT", 8)
    for n in range(20):
        history.add(str(n), "x")
    lines = history.FILE.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 8 and json.loads(lines[-1])["text"] == "19"


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setattr(remote, "PIPE", r"\\.\pipe\JarvisRequestsTest")
    got = []
    remote.serve(lambda text: got.append(text) or ("Jarvis is busy." if text == "busy" else ""))
    return got


def test_requests_arrive_and_a_refusal_comes_back(line):
    remote.send("open notepad é")
    assert line == ["open notepad é"]
    with pytest.raises(RuntimeError, match="busy"):
        remote.send("busy")
    # Without the right key nothing gets in, and the next real request still does.
    key = remote.KEY_FILE.read_bytes()
    remote.KEY_FILE.write_bytes(b"wrong")
    with pytest.raises(Exception):
        remote.send("evil")
    remote.KEY_FILE.write_bytes(key)
    remote.send("again")
    assert line == ["open notepad é", "busy", "again"]


def test_sending_without_a_running_jarvis_says_so(monkeypatch):
    monkeypatch.setattr(remote, "PIPE", r"\\.\pipe\JarvisNobodyHere")
    with pytest.raises(RuntimeError, match="isn't running"):
        remote.send("hello")


def test_a_card_with_an_unknown_picture_is_an_error():
    with pytest.raises(ValueError):
        glance.Glance("1", icon="unicorn")


# --- who may say yes ---------------------------------------------------------------
@pytest.fixture
def outside():
    """A listener that only queues, asked by another program."""
    import queue

    from jarvis.voice.listener import Listener

    lis = object.__new__(Listener)
    lis.events, lis._busy = queue.Queue(), False
    return lis


@pytest.mark.parametrize("words", ["yes", " Yes. ", "yes, do it", "go ahead"])
def test_a_program_cannot_say_yes_for_you(outside, words):
    from jarvis import approval

    assert approval.is_yes(words)  # it would have counted, typed by you
    assert "Only you" in outside.request_from_outside(words)
    assert outside.events.empty()


def test_a_program_waits_while_jarvis_asks_you_something(outside, monkeypatch):
    from jarvis import approval

    monkeypatch.setattr(approval, "waiting", lambda: "Shall I click Send?")
    assert "Only you" in outside.request_from_outside("open notepad")
    monkeypatch.setattr(approval, "waiting", lambda: None)
    assert outside.request_from_outside("open notepad") == ""
    assert outside.events.get_nowait() == ("typed", "open notepad")
