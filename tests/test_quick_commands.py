"""Quick commands (timer, volume, pause...) finish without a second model round."""

from unittest.mock import patch

from jarvis import brain


def _round(*calls, content=""):
    """A fake model reply that calls the given (name, result-ignored) tools."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": name, "arguments": "{}"}}
            for i, name in enumerate(calls)
        ],
    }


def _ask(rounds, tools, session="quick-test"):
    """Run brain.ask with faked model rounds and tools; return (reply, spoken, model calls)."""
    spoken = []
    with (
        patch.object(brain, "_stream_round", side_effect=rounds) as model,
        patch.dict(brain.TOOL_FUNCTIONS, tools),
    ):
        reply = brain.ask("do it", session_id=session, on_sentence=spoken.append)
    history = brain._conversations[session]
    brain.forget(session)
    return reply, spoken, model.call_count, history


def test_quick_command_skips_the_second_round_and_speaks_the_confirmation():
    reply, spoken, rounds, history = _ask(
        [_round("set_timer")], {"set_timer": lambda **_: "Timer 3 set for 5 minutes."})
    assert rounds == 1  # no second model call just to say "done"
    assert spoken == ["Timer 3 set for 5 minutes."]
    assert reply == "Timer 3 set for 5 minutes."
    # The conversation ends with an assistant answer, so the next turn reads normally.
    assert history[-1] == {"role": "assistant", "content": "Timer 3 set for 5 minutes."}


def test_several_quick_commands_are_said_together_in_tidy_words():
    reply, spoken, rounds, _ = _ask(
        [_round("set_brightness", "set_volume", "media")],
        {"set_brightness": lambda **_: "Laptop screen brightness is 50%.",
         "set_volume": lambda **_: "Volume is 20% on Speakers (Realtek Audio).",
         "media": lambda **_: "Pressed play/pause."})
    assert rounds == 1
    assert spoken == ["Brightness is 50%. Volume is 20%. Done."]


def test_what_the_model_already_said_is_not_repeated():
    reply, spoken, rounds, _ = _ask(
        [_round("lock_screen", content="Locking it.")], {"lock_screen": lambda **_: "Locked."})
    assert rounds == 1
    assert spoken == []  # "Locking it." was spoken while streaming (by the real _stream_round)
    assert reply == "Locking it."


def test_a_failed_quick_command_goes_back_to_the_model():
    reply, spoken, rounds, _ = _ask(
        [_round("set_alarm"), {"role": "assistant", "content": "That time has passed."}],
        {"set_alarm": lambda **_: "That time has already passed. Ask for a future time."})
    assert rounds == 2  # the model explains the failure
    assert reply == "That time has passed."


def test_a_round_mixing_quick_and_other_tools_goes_back_to_the_model():
    reply, spoken, rounds, _ = _ask(
        [_round("set_volume", "get_weather"), {"role": "assistant", "content": "Sunny, volume set."}],
        {"set_volume": lambda **_: "Volume is 20% on Speakers.", "get_weather": lambda **_: "Sunny"})
    assert rounds == 2  # the weather still has to be read out


def test_opening_an_app_is_not_a_quick_command():
    # "open WhatsApp and tell me who messaged" starts with open_app: it must continue.
    reply, spoken, rounds, _ = _ask(
        [_round("open_app"), {"role": "assistant", "content": "Your mom messaged last."}],
        {"open_app": lambda **_: "Opened WhatsApp; its window ('WhatsApp') is in front."})
    assert rounds == 2


def test_quick_success_prefixes_match_the_real_tools():
    # If a tool's wording changes, the quick path quietly stops working (it
    # falls back to a second round). Reading the volume is safe to run for real.
    from jarvis.tools import laptop

    prefixes, _ = brain._QUICK_TOOLS["set_volume"]
    assert laptop.get_volume().startswith(prefixes)
