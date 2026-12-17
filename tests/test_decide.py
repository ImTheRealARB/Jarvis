"""The follow-up check (jarvis/decide.py) and how brain.ask and the listener use it.
No model is called: decide.said_to_jarvis and the brain's stream are faked."""
import json
import time
from unittest.mock import patch

import pytest

from jarvis import brain, decide, llm, timing


# --- reading the model's one word ---------------------------------------------------------
@pytest.mark.parametrize("reply, meant", [("yes", True), ("Yes.", True), (" no", False), ("No!", False)])
def test_parse_reads_yes_and_no(reply, meant):
    assert decide.parse(reply) is meant


def test_parse_refuses_anything_else():
    with pytest.raises(llm.ModelError):
        decide.parse("Maybe, it depends")  # never guessed either way


# --- the gate inside brain.ask -------------------------------------------------------------
class _Stream:
    """A model reply: some text, or one tool call."""

    def __init__(self, tool=None):
        self.tool = tool

    def __iter__(self):
        if self.tool:
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {
                "name": self.tool, "arguments": json.dumps({})}}]}}]}
        else:
            yield {"choices": [{"delta": {"content": "Tomorrow is sunny too."}}]}

    def close(self):
        pass


def _verdict(monkeypatch, answer):
    """A real Verdict whose model call is faked: True, False, or an exception to raise."""
    def fake(heard, last_reply):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(decide, "said_to_jarvis", fake)
    return decide.Verdict("heard text", "It's 24 degrees.")


_last = {}  # what the last _ask left behind, readable even after it raised


def _ask(text, gate, tool=None, tools=None):
    said, ran = [], []
    _last["said"] = said
    funcs = tools or {"open_app": lambda **kw: ran.append("open_app") or "Opened Spotify."}
    with (
        patch.object(brain, "_open_stream", lambda session, **request: _Stream(tool)),
        patch.dict(brain.TOOL_FUNCTIONS, funcs, clear=True),
    ):
        try:
            reply = brain.ask(text, session_id="decide-test", on_sentence=said.append, gate=gate)
        finally:
            history = list(brain._conversations.get("decide-test", []))
            _last["history"] = history
            brain.forget("decide-test")
    return reply, said, ran, history


def test_a_yes_lets_the_answer_through(monkeypatch):
    reply, said, _, _ = _ask("and tomorrow?", _verdict(monkeypatch, True))
    assert reply == "Tomorrow is sunny too."
    assert said == ["Tomorrow is sunny too."]


def test_a_no_says_nothing_and_erases_the_turn(monkeypatch):
    with pytest.raises(decide.NotForJarvis):
        _ask("haha that's so funny", _verdict(monkeypatch, False))
    assert _last["said"] == []
    assert [m["role"] for m in _last["history"]] == ["system"]  # the side talk left no trace


def test_a_no_stops_a_tool_before_it_runs(monkeypatch):
    ran = []
    tools = {"open_app": lambda **kw: ran.append("open_app") or "Opened."}
    with pytest.raises(decide.NotForJarvis):
        _ask("open spotify for him", _verdict(monkeypatch, False), tool="open_app", tools=tools)
    assert ran == []


def test_an_instant_command_skips_the_check(monkeypatch):
    def never():
        raise AssertionError("the gate must not be waited for")
    reply, _, _, _ = _ask("volume up", never, tools={"set_volume": lambda **kw: "Volume is 40% on Speakers."})
    assert "40" in reply


def test_a_failed_check_is_logged_and_the_request_goes_ahead(monkeypatch, capsys):
    reply, _, _, _ = _ask("and tomorrow?", _verdict(monkeypatch, llm.ModelError("HTTP 500")))
    assert reply == "Tomorrow is sunny too."
    assert "check failed" in capsys.readouterr().out


# --- the listener ends the conversation quietly -------------------------------------------
def test_listener_marks_ignored_talk_and_logs_it(tmp_path, monkeypatch):
    listener = pytest.importorskip("jarvis.voice.listener")
    monkeypatch.setattr(timing, "LOG_FILE", tmp_path / "timing.jsonl")
    lis = object.__new__(listener.Listener)
    lis.ignored, lis.last_reply = False, "It's 24 degrees."

    def not_for_me(text, speaker, clock, gate=None):
        raise decide.NotForJarvis(text)

    lis._answer = not_for_me
    finished = []

    class Quiet:
        def say(self, _):
            raise AssertionError("nothing may be said")

        def finish(self):
            finished.append(True)

    clock = timing.Clock(time.monotonic(), "follow-up", "haha")
    lis._respond("haha", Quiet(), clock)
    assert lis.ignored and finished
    assert clock.error == "not for Jarvis"
    assert lis.last_reply == "It's 24 degrees."  # kept for the next follow-up
