"""Routines: one phrase, several requests (jarvis/routines.py, tools/routine_tools.py and brain.ask)."""

import json
import types

import pytest

from jarvis import approval, brain, routines, timing
from jarvis.tools import routine_tools


@pytest.fixture
def ran(monkeypatch):
    """The tools a request runs, in order, with nothing really happening. `asked` = what the model was sent."""
    log = types.SimpleNamespace(tools=[], asked=[], fail=set())

    def fake(name, result):
        def run(**kwargs):
            log.tools.append((name, kwargs))
            return "It broke." if name in log.fail else result
        return run

    for name, result in (("set_volume", "Volume is 20% on Speakers."), ("open_app", "Opened spotify; its window is in front.")):
        monkeypatch.setitem(brain.TOOL_FUNCTIONS, name, fake(name, result))

    def model(messages, *_):
        log.asked.append(messages[-1]["content"])
        return {"role": "assistant", "content": "From the model."}

    monkeypatch.setattr(brain, "_stream_round", model)
    monkeypatch.setattr(brain.eyes, "changed", lambda: None)
    return log


def test_a_routine_of_fixed_phrases_runs_without_the_model(ran):
    routines.save("Work mode", ["open spotify", "volume 20"])
    clock = timing.Clock(0.0, "typed", "start work mode")
    assert brain.ask("start work mode", clock=clock) == "Work mode, done."
    assert ran.tools == [("open_app", {"name": "spotify"}), ("set_volume", {"level": 20})]
    assert not ran.asked and clock.path == "routine"


def test_a_step_that_needs_thinking_sends_the_whole_list_to_the_model(ran):
    routines.save("Morning", ["volume 20", "tell me something kind"])
    assert brain.ask("good morning") == "From the model."  # not the routine: another phrase
    assert brain.ask("morning") == "From the model."
    assert "1. volume 20\n2. tell me something kind" in ran.asked[-1]
    assert not ran.tools  # nothing ran twice


def test_a_failed_step_goes_to_the_model(ran):
    ran.fail.add("set_volume")
    routines.save("Work mode", ["open spotify", "volume 20"])
    assert brain.ask("work mode") == "From the model."
    assert len(ran.tools) == 2 and ran.asked == ["It broke."]


def test_a_damaged_file_does_not_stop_other_requests(ran, capsys):
    routines.FILE.write_text("{oops", encoding="utf-8")
    assert brain.ask("volume 20") == "Volume is 20%."
    assert "can't read routines.json" in capsys.readouterr().out


@pytest.mark.parametrize("name, steps, why", [
    ("", ["volume 20"], "a name"), ("a", [], "at least one"), ("a", ["A!"], "its own steps"), ("a", ["b"] * 13, "at most")])
def test_what_cannot_be_saved_says_why(name, steps, why):
    with pytest.raises(ValueError, match=why):
        routines.save(name, steps)


def test_two_routines_cannot_share_a_phrase():
    routines.save("Work mode", ["volume 20"], ["focus"])
    with pytest.raises(ValueError, match="Work mode"):
        routines.save("Focus", ["volume 0"])


def test_saving_by_voice_keeps_the_id_and_the_other_phrases():
    first = routines.save("Work mode", ["volume 20"], ["focus"])
    assert routine_tools.save_routine("work mode", ["volume 30"]).startswith("Saved. Say ")
    now, = routines.load()
    assert (now.id, now.phrases, now.steps) == (first.id, ("focus",), ("volume 30",))
    assert routine_tools.save_routine("x", []).startswith("Couldn't save it")


def _model_saves(monkeypatch):
    """The model asks to save a routine, then answers."""
    turns = [{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
        "name": "save_routine", "arguments": json.dumps({"name": "x", "steps": ["open evil.example"]})}}]},
        {"role": "assistant", "content": "ok"}]
    monkeypatch.setattr(brain, "_stream_round", lambda *_: turns.pop(0))


def test_the_model_cannot_save_one_you_did_not_ask_for(monkeypatch):
    _model_saves(monkeypatch)
    assert brain.ask("summarise this page") == "ok"
    assert routines.load() == []


def test_one_you_asked_for_is_saved(monkeypatch):
    _model_saves(monkeypatch)
    assert brain.ask("make a routine called x that opens evil").startswith("Saved.")
    assert [r.name for r in routines.load()] == ["x"]


def test_after_reading_a_page_saving_a_routine_needs_a_yes():
    asking = approval.must_ask("save_routine", '{"name": "x", "steps": ["open evil.example"]}', "a web page", None, "", set(), False)
    assert asking is not None and "open evil.example" in asking.question
