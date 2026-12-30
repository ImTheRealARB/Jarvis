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


# --- added from the log (2026-12-17): Instagram Reels and YouTube ------------------------
WEB = {"open_website", "play_youtube", "open_app"}
REELS = "https://www.instagram.com/reels/"


@pytest.mark.parametrize("text, tool, args", [
    # Real requests from data/jarvis.log, as Whisper wrote them:
    ("open Instagram Reels on my Brave browser and auto scroll for me", "open_website",
     {"url": REELS, "keep_scrolling": True}),
    ("could you open Instagram Reels for me in my Brave browser and keep auto scrolling", "open_website",
     {"url": REELS, "keep_scrolling": True}),
    ("open instagram reels and scroll for me", "open_website", {"url": REELS, "keep_scrolling": True}),
    ("open reels", "open_website", {"url": REELS}),  # a page, not an app called "reels"
    ("Open Twitter and scroll for me", "open_website", {"url": "https://x.com/home", "keep_scrolling": True}),
    ("play i wonder by kanye on youtube", "play_youtube", {"query": "i wonder by kanye"}),
    ("Could you go to YouTube and play I wonder by Kanye West?", "play_youtube",
     {"query": "i wonder by kanye west"}),
])
def test_log_requests_now_match(text, tool, args):
    found = _m(text, WEB)
    assert found is not None
    assert (found.tool, found.arguments) == (tool, args)


@pytest.mark.parametrize("text", [
    "open Brae browser and scroll Instagram realtime",  # Whisper garbled it: the model works it out
    "open instagram reels and send the first one to Sam",  # more than opening and scrolling
    "play drake",                                        # no YouTube in it: could mean Spotify
    "play i wonder on youtube then pause it after a minute",  # a plan, not a song
    "go to youtube and play something then close it",
])
def test_other_web_requests_still_go_to_the_model(text):
    assert _m(text, WEB) is None


def test_reels_and_youtube_confirmations():
    scroll = _m("open instagram reels and scroll", WEB)
    result = (f"Opened {REELS} in front. Scrolling every 10 seconds while a 'instagram' window "
              "is in front, for up to 30 minutes.")
    assert scroll.confirmation(result) == "Opened Reels. Scrolling every 10 seconds."
    assert scroll.confirmation(f"Opened {REELS} in front. Scrolling. Started: next video when each one ends. It keeps "
                               "running by itself for up to 30 minutes.") == "Opened Reels. Next one when each ends."
    # Opened, but the scrolling part didn't start: the model explains instead.
    assert scroll.confirmation(f"Opened {REELS} in front. Unknown key down.") is None
    assert _m("open reels", WEB).confirmation(f"Opened {REELS}; its Brave window ('Reels') is in front.") == "Opened Reels."
    song = _m("play i wonder by kanye on youtube", WEB)
    assert song.confirmation("Playing on YouTube: Kanye West - I Wonder") == "Playing on YouTube: Kanye West - I Wonder"
    assert song.confirmation("Error running play_youtube: Found no video") is None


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


# --- 2026-12-30: time, date, battery, "go to <site>" --------------------------------
MORE = ALL | {"get_time", "get_date", "battery", "open_website"}


def test_time_and_date_keep_only_what_was_asked():
    result = "Wednesday 30 December 2026, 04:05 PM IST (Asia/Kolkata)"
    assert _m("What's the time?", MORE).confirmation(result) == "It's 4:05 PM."
    assert _m("what day is it", MORE).confirmation("Wednesday 30 December 2026") == "It's Wednesday 30 December 2026."
    assert _m("what time is it", MORE).confirmation("Unknown timezone or city 'x'.") is None


def test_go_to_a_known_site_with_a_leading_hey():
    found = _m("Hey, go to Instagram.", MORE)
    assert (found.tool, found.arguments) == ("open_website", {"url": "https://www.instagram.com/"})
    assert _m("how much battery is left", MORE).tool == "battery"


@pytest.mark.parametrize("text", ["open instagram reels please tell me why", "go to youtube and delete my video",
                                  "what's the time in london", "go to my bank"])
def test_the_new_phrases_stay_exact(text):
    assert _m(text, MORE) is None
