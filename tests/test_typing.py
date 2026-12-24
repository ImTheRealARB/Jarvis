"""
Tests for typed input and text replies: how a text reply is handed to the
display and how typed text reaches the listener (how the display looks:
test_hud.py). Nothing here opens a window or calls a model.
"""

import queue
import time
from types import SimpleNamespace

from jarvis import stop
from jarvis.voice import audio, indicator, listener


# --- text replies -------------------------------------------------------------------
def test_reading_time_grows_with_the_words():
    assert audio.reading_seconds("Done.") < audio.reading_seconds("It is 26 degrees and cloudy in Bengaluru today.")


def test_text_reply_shows_the_whole_reply_without_sound_or_waiting(monkeypatch):
    replies, states = [], []
    monkeypatch.setattr(audio.indicator, "set_reply", replies.append)
    monkeypatch.setattr(audio.indicator, "set_state", states.append)
    monkeypatch.setattr(audio.indicator, "get_state", lambda: "thinking")
    monkeypatch.setattr(audio, "play", lambda *a, **k: (_ for _ in ()).throw(AssertionError("made a sound")))
    speaker = audio.TextReply()
    speaker.say("Excalidraw's open.")
    speaker.say("  ")  # nothing to show
    speaker.say("Want a diagram?")
    started = time.monotonic()
    speaker.finish()
    assert time.monotonic() - started < 0.05  # nothing to wait for: the overlay keeps it up
    assert replies == ["Excalidraw's open.", "Excalidraw's open. Want a diagram?"] and speaker.spoke
    assert states == ["replying", "replying"]


def test_text_reply_drops_words_after_stop(monkeypatch):
    replies = []
    monkeypatch.setattr(audio.indicator, "set_reply", replies.append)
    monkeypatch.setattr(audio.indicator, "set_state", lambda s: None)
    speaker = audio.TextReply()
    speaker.say("First.")
    try:
        stop._flag.set()  # the brake, without running other modules' stop handlers
        speaker.say("Never shown.")
    finally:
        stop.clear()
    assert replies == ["First."]


# --- typed text reaching the listener ---------------------------------------------
def _fake_listener(busy=False):
    return SimpleNamespace(_busy=busy, events=queue.Queue())


def test_typed_text_becomes_a_typed_event_when_idle(monkeypatch):
    monkeypatch.setattr(listener.indicator, "get_state", lambda: "idle")
    fake = _fake_listener()
    listener.Listener.request_typed(fake, "what's the weather")
    assert fake.events.get_nowait() == ("typed", "what's the weather")


def test_typed_text_is_dropped_while_jarvis_is_busy():
    fake = _fake_listener(busy=True)
    listener.Listener.request_typed(fake, "hello")
    assert fake.events.empty()


def test_a_yes_button_works_while_jarvis_listens(monkeypatch):
    # The buttons show exactly while the microphone is open for your answer.
    # The text used to be dropped in every state but idle.
    monkeypatch.setattr(listener.indicator, "get_state", lambda: "listening")
    fake = _fake_listener()
    listener.Listener.request_typed(fake, "yes")
    assert fake.events.get_nowait() == ("typed", "yes")


def test_typing_does_not_cross_fade_on_every_key():
    # Each key changed the card, and a cross-fade per key made the text flicker.
    a = indicator.Card(kind="input", text="hel", caret=3)
    b = indicator.Card(kind="input", text="hell", caret=4)
    assert a.fade_key() == b.fade_key()
    assert a.key() != b.key()  # the renderer still redraws the new text
    # Replies still cross-fade when their words change.
    assert indicator.Card(lines=("One",)).fade_key() != indicator.Card(lines=("Two",)).fade_key()
