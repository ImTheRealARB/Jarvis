"""Instant shortcuts: fixed-meaning requests run their tool with no model call."""

from unittest.mock import patch

import pytest

from jarvis import brain, instant

ALL = {"set_volume", "set_brightness", "media", "press_keys", "lock_screen", "set_timer", "open_app"}


def _m(text, available=ALL):
    return instant.match(text, available)


# --- the matcher ------------------------------------------------------------------
@pytest.mark.parametrize("text, tool, args", [
    ("Volume up.", "set_volume", {"change": 10}),
    ("Jarvis, please turn the volume down", "set_volume", {"change": -10}),
    ("set volume to 35%", "set_volume", {"level": 35}),
    ("volume 250", "set_volume", {"level": 100}),  # clamped like the tool does
    ("mute", "set_volume", {"mute": True}),
    ("brightness to 40 percent", "set_brightness", {"level": 40}),
    ("pause", "media", {"action": "play_pause"}),
    ("Next song!", "media", {"action": "next"}),
    ("next tab", "press_keys", {"keys": "ctrl+tab"}),
    ("zoom out", "press_keys", {"keys": "ctrl+-"}),
    ("lock the screen", "lock_screen", {}),
    ("set a timer for 5 minutes", "set_timer", {"seconds": 300}),
    ("timer for ten seconds", "set_timer", {"seconds": 10}),
    ("start a timer for an hour", "set_timer", {"seconds": 3600}),
    ("open notepad", "open_app", {"name": "notepad"}),
    ("Open the Calculator.", "open_app", {"name": "calculator"}),
])
def test_fixed_requests_match(text, tool, args):
    found = _m(text)
    assert found is not None
    assert (found.tool, found.arguments) == (tool, args)


@pytest.mark.parametrize("text", [
    "open notepad and write a poem",       # more than an app name: the model plans it
    "open whatsapp then tell me who messaged",
    "open github.com",                      # a website, not an app
    "open settings",                        # has its own tool
    "open it",
    "volume up a lot and play drake",
    "what is the volume",
    "set a timer for pasta",                # no length: the model asks
    "play some drake",                      # not bare "play"
    "next week's meeting",
    "",
])
def test_anything_else_goes_to_the_model(text):
    assert _m(text) is None


def test_a_tool_that_is_switched_off_never_matches():
    assert _m("next tab", available={"media"}) is None  # Permissions > Control apps is off


def test_confirmation_only_when_the_tool_succeeded():
    vol = _m("volume up")
    assert vol.confirmation("Volume is 40% on Speakers (Realtek).") == "Volume is 40%."
    assert vol.confirmation("Error running set_volume: no audio device") is None
    app = _m("open notepad")
    assert app.confirmation("Opened Notepad; its window ('Untitled') is in front.") == "Opened Notepad."
    assert app.confirmation("No app called 'notepad' in the Start menu.") is None


# --- inside brain.ask ---------------------------------------------------------------
def _ask(text, tools, rounds=()):
    spoken = []
    with (
        patch.object(brain, "_stream_round", side_effect=list(rounds)) as model,
        patch.dict(brain.TOOL_FUNCTIONS, tools, clear=True),
    ):
        reply = brain.ask(text, session_id="instant-test", on_sentence=spoken.append)
    history = brain._conversations[ "instant-test"]
    brain.forget("instant-test")
    return reply, spoken, model.call_count, history


def test_shortcut_makes_no_model_call_and_speaks_the_confirmation():
    reply, spoken, model_calls, history = _ask(
        "volume up", {"set_volume": lambda **kw: f"Volume is 40% on Speakers. {kw}"})
    assert model_calls == 0
    assert spoken == [reply] and reply.startswith("Volume is 40%")
    assert history[-1] == {"role": "assistant", "content": reply}  # next turn reads normally


def test_failed_shortcut_hands_over_to_the_model():
    model_reply = {"role": "assistant", "content": "I couldn't find that app."}
    reply, _, model_calls, history = _ask(
        "open notepad", {"open_app": lambda **kw: "No app called 'notepad' in the Start menu."},
        rounds=[model_reply])
    assert model_calls == 1  # the model saw the failure and answered
    assert reply == "I couldn't find that app."
    assert any(m.get("role") == "tool" and "No app called" in m["content"] for m in history)


def test_normal_requests_still_use_the_model():
    model_reply = {"role": "assistant", "content": "Sunny."}
    reply, _, model_calls, _ = _ask("what's the weather", {"set_volume": lambda **kw: "x"}, rounds=[model_reply])
    assert (reply, model_calls) == ("Sunny.", 1)
