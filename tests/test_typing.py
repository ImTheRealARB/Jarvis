"""
Tests for typed input and text replies: the overlay's idle controls and
typing pill (where a click lands), how a text reply is shown and kept on
screen, and how typed text reaches the listener. Nothing here opens a
window or calls a model.
"""

import queue
import time
from types import SimpleNamespace

import numpy as np

from jarvis import stop
from jarvis.voice import audio, indicator, listener


def _look(card, **extra):
    """The overlay at rest showing `card` (as the window thread would build it)."""
    w, h = indicator.card_size(card)
    return indicator.Look(orb_r=indicator._R_HOVER, orb_look=indicator.ORB_LOOKS["idle"], appear=1.0,
                          pill_w=w, pill_h=h, card=card, **extra)


# --- where a click lands -------------------------------------------------------------
def test_idle_controls_are_mic_keyboard_gear_in_a_row():
    look = _look(indicator.Card(kind="controls"))
    left, top, right, bottom = indicator.pill_box(look)
    mid = (top + bottom) / 2
    cx = indicator._CW / 2
    gap = indicator._BUTTON_GAP
    assert indicator.element_at(look, cx - gap, mid) == "mic"
    assert indicator.element_at(look, cx, mid) == "keys"
    assert indicator.element_at(look, cx + gap, mid) == "gear"
    assert indicator.element_at(look, indicator._ORB_CX, indicator._ORB_CY) == "orb"  # click the orb to talk
    assert indicator.element_at(look, 5, indicator._CH - 5) is None  # see-through: clicks pass through


def test_typing_pill_offers_send_only_with_text():
    empty = _look(indicator.Card(kind="input", text=""))
    ready = _look(indicator.Card(kind="input", text="hello", caret=5))
    left, top, right, bottom = indicator.pill_box(ready)
    send = (right - 6 - indicator._SEND_R, (top + bottom) / 2)
    assert indicator.element_at(ready, *send) == "send"
    assert indicator.element_at(empty, *send) == "pill"


def test_typing_pill_draws_the_text_and_a_cyan_caret():
    img = indicator.render_preview_image("idle", card=indicator.Card(kind="input", text="weather", caret=7))
    arr = np.asarray(img).astype(int)
    left, top, right, bottom = indicator.pill_box(_look(indicator.Card(kind="input", text="weather", caret=7)))
    band = arr[int(top) + 4:int(bottom) - 4, int(left) + 10:int(right) - 40]
    cyan = (band[..., 2] > 200) & (band[..., 1] > 170) & (band[..., 0] < 140)
    dark_text = band[..., :3].sum(axis=2) < 200
    assert cyan.any() and dark_text.any()  # the caret and the typed word, on light glass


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


def test_a_reply_stays_on_screen_until_read_then_goes():
    now = time.monotonic()
    snap = indicator.Snapshot("idle", "", "", "Excalidraw's open.", now + 2.0, None)
    card = indicator.layout_card(snap, now)
    assert card is not None and card.body == ("Excalidraw's open.",) and not card.stop
    assert indicator.layout_card(snap, now + 2.1) is None  # read: the pill tucks back into the orb


# --- typed text reaching the listener ---------------------------------------------
def _fake_listener(busy=False):
    return SimpleNamespace(_busy=busy, events=queue.Queue())


def test_typed_text_becomes_a_typed_event_when_idle(monkeypatch):
    monkeypatch.setattr(listener.indicator, "get_state", lambda: "idle")
    fake = _fake_listener()
    listener.Listener.request_typed(fake, "what's the weather")
    assert fake.events.get_nowait() == ("typed", "what's the weather")


def test_typed_text_is_dropped_while_jarvis_is_busy(monkeypatch):
    monkeypatch.setattr(listener.indicator, "get_state", lambda: "thinking")
    for fake in (_fake_listener(busy=True), _fake_listener()):
        listener.Listener.request_typed(fake, "hello")
        assert fake.events.empty()


def test_typing_does_not_cross_fade_on_every_key():
    # Each key changed the card, and a cross-fade per key made the text flicker.
    a = indicator.Card(kind="input", text="hel", caret=3)
    b = indicator.Card(kind="input", text="hell", caret=4)
    assert a.fade_key() == b.fade_key()
    assert a.key() != b.key()  # the renderer still redraws the new text
    # Replies still cross-fade when their words change.
    assert indicator.Card(body=("One",)).fade_key() != indicator.Card(body=("Two",)).fade_key()
