""""Again" and "a little more": the last small adjustment once more, with no model call."""

import json
from unittest import mock

import pytest

from jarvis import brain, instant
from jarvis.tools import desktop

ALL = {"set_volume", "set_brightness", "scroll", "press_keys", "media", "open_app"}


def did(name, arguments, result="Volume is 60% on Speakers."):
    """A conversation whose last request was this one action."""
    return [{"role": "system", "content": ""}, {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": name, "arguments": json.dumps(arguments)}}]},
            {"role": "tool", "tool_call_id": "1", "content": result}, {"role": "assistant", "content": "ok"}]


@pytest.mark.parametrize("name, args, result, again, little", [
    ("set_volume", {"change": 10}, "Volume is 60%", {"change": 10}, {"change": 5}),
    ("set_volume", {"change": -20}, "Volume is 40%", {"change": -20}, {"change": -5}),
    ("set_brightness", {"change": -10}, "Laptop screen brightness is 40%", {"change": -10}, {"change": -5}),
    ("scroll", {"direction": "up"}, "Scrolled up one page", {"direction": "up"}, {"direction": "up", "little": True}),
    ("press_keys", {"keys": "Ctrl+="}, "Pressed Ctrl+=", {"keys": "ctrl+="}, {"keys": "ctrl+="}),
    ("press_keys", {"keys": "pagedown"}, "Pressed pagedown", {"direction": "down"}, {"direction": "down", "little": True}),
    ("press_keys", {"keys": "ctrl+tab"}, "Pressed ctrl+tab", {"keys": "ctrl+tab"}, None),
    ("media", {"action": "next"}, "Pressed next.", {"action": "next"}, None),
])
def test_the_last_adjustment_is_repeated(name, args, result, again, little):
    earlier = did(name, args, result)
    assert instant.repeat("Jarvis, do that again please", earlier, ALL).arguments == again
    found = instant.repeat("A little more.", earlier, ALL)
    assert (found.arguments if found else None) == little


@pytest.mark.parametrize("name, args, result", [
    ("set_volume", {"level": 30}, "Volume is 30%"),  # no direction to go on in
    ("set_volume", {"mute": True}, "Volume is 30%"),
    ("media", {"action": "play_pause"}, "Pressed play/pause."),
    ("press_keys", {"keys": "ctrl+w"}, "Pressed ctrl+w"),  # closes something
    ("press_keys", {"keys": "enter"}, "Pressed enter"),  # could send something
    ("type_text", {"text": "hi"}, "Typed 2 characters"),
    ("click", {"target": "Send"}, "Done: pressed Send"),
    ("open_app", {"name": "Notepad"}, "Opened Notepad"),
    ("set_volume", {"change": 10}, "Error running set_volume: no audio device"),
])
def test_everything_else_is_left_to_the_model(name, args, result):
    for text in ("again", "a little more"):
        assert instant.repeat(text, did(name, args, result), ALL | {name}) is None


def test_only_the_very_last_request_counts():
    earlier = did("set_volume", {"change": 10})
    assert instant.repeat("again", [], ALL) is None
    assert instant.repeat("again", earlier + [{"role": "user", "content": "what's the time"},
                                              {"role": "assistant", "content": "Six."}], ALL) is None
    two = did("set_volume", {"change": 10})
    two[2]["tool_calls"].append({"id": "2", "function": {"name": "open_app", "arguments": "{}"}})
    assert instant.repeat("again", two, ALL) is None


def test_the_whole_request_must_match_and_the_tool_be_on():
    earlier = did("set_volume", {"change": 10})
    assert instant.repeat("tell me a little more", earlier, ALL) is None
    assert instant.repeat("open it again", earlier, ALL) is None
    assert instant.repeat("again", earlier, {"open_app"}) is None


def test_a_chain_of_requests_makes_no_model_call():
    volume = mock.Mock(return_value="Volume is 60% on Speakers.")
    with mock.patch.object(brain, "_stream_round", return_value={"role": "assistant", "content": "Of what?"}) as model, \
            mock.patch.dict(brain.TOOL_FUNCTIONS, {"set_volume": volume}):
        for text in ("volume up", "again", "a little more", "a little more", "again"):
            brain.ask(text, "again-test")
        assert [c.kwargs["change"] for c in volume.call_args_list] == [10, 10, 5, 5, 5]
        assert model.call_count == 0
        brain.ask("tell me a joke", "again-test")
        brain.ask("again", "again-test")  # another joke, not more volume
        assert model.call_count == 2 and volume.call_count == 5
    brain.forget("again-test")


@pytest.mark.parametrize("args, key, presses", [
    ({"direction": "down"}, 0x22, 1), ({"direction": "up"}, 0x21, 1),
    ({"direction": "down", "little": True}, 0x28, 8), ({"direction": "up", "little": True}, 0x26, 8)])
def test_scroll_presses_the_right_keys(monkeypatch, args, key, presses):
    sent = []
    monkeypatch.setattr(desktop, "_user32", mock.Mock(SendInput=lambda n, array, size: sent.extend(e.ki.wVk for e in array) or n))
    monkeypatch.setattr(desktop, "_front_window_title", lambda: "X")
    monkeypatch.setattr(desktop.config, "DRY_RUN", False)
    result = desktop.scroll(**args)
    assert sent == [key] * presses * 2  # each press is down + up
    assert instant._scroll(**args).confirmation(result) == "Done."


def test_the_model_is_not_told_about_scroll():
    assert "scroll" not in {t["function"]["name"] for t in brain.TOOLS}
    assert instant.match("scroll down", ALL).arguments == {"direction": "down"}
    assert instant.match("scroll down and read it to me", ALL) is None
