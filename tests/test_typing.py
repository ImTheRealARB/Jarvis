"""
Tests for phase 7, typed input: where the pill's text box opens, how a
silent reply is split for the HUD caption and paced, and how typed text
reaches the listener. Nothing here opens a window or calls a model.
"""

import queue
import time
from types import SimpleNamespace

from jarvis import stop
from jarvis.voice import audio, indicator, listener

WORK = (0, 0, 1920, 1032)  # a 1080p screen minus a 48 px taskbar


# --- where the box opens -----------------------------------------------------------
def test_box_opens_centred_just_above_the_pill():
    x, y = indicator.box_position((900, 980), WORK)
    assert x + indicator._BOX_W // 2 == 900 + indicator._PW // 2
    assert y + indicator._BOX_H == 980 - 8


def test_box_goes_below_a_pill_at_the_top_and_stays_on_screen_at_the_edges():
    x, y = indicator.box_position((5, 10), WORK)
    assert y == 10 + indicator._PH + 8  # no room above: below
    assert x == 0  # pushed back on screen, not hanging off the left edge
    x, _ = indicator.box_position((1900, 980), WORK)
    assert x == 1920 - indicator._BOX_W


def test_pill_draws_the_keyboard_button_and_its_hover():
    plain, hover = indicator._render_pill(None), indicator._render_pill("keys")
    assert plain.size == (indicator._PW, indicator._PH)
    centre = (indicator._KEYS_X + 10, indicator._PH // 2 + 9)  # inside the hover disc, off the icon
    assert plain.getpixel(centre) != hover.getpixel(centre)


def test_pill_has_a_gear_button_that_opens_nothing_else():
    # The gear is a real button again (not a right-click menu): clicking its
    # centre must hit "gear", and the grip must stay a drag area.
    mid = indicator._PH / 2
    assert indicator.pill_button_at(indicator._GEAR_X, mid) == "gear"
    assert indicator.pill_button_at(indicator._KEYS_X, mid) == "keys"
    assert indicator.pill_button_at(indicator._MIC_X, mid) == "mic"
    assert indicator.pill_button_at(indicator._GRIP_X, mid) is None
    plain, hover = indicator._render_pill(None), indicator._render_pill("gear")
    centre = (indicator._GEAR_X + 10, indicator._PH // 2 + 9)  # inside the hover disc, off the cog
    assert plain.getpixel(centre) != hover.getpixel(centre)


def test_typed_box_send_button_lights_accent_only_with_text():
    idle, ready = indicator.render_box(False), indicator.render_box(True)
    assert idle.size == (indicator._BOX_W, indicator._BOX_H)
    # A point on the send disc, beside the arrow.
    spot = (indicator._SEND_CX + 9, indicator._BOX_H // 2 + 6)
    assert ready.getpixel(spot) == indicator.style.ACCENT
    assert idle.getpixel(spot) != indicator.style.ACCENT
    # The corners are the colour-key colour, so Windows makes them see-through.
    assert idle.getpixel((0, 0)) == indicator._KEY


# --- silent replies ----------------------------------------------------------------
def test_caption_pieces_fit_two_lines_and_keep_every_word_in_order():
    # The HUD shows up to two lines of text, so each piece must wrap into at most two.
    text = ("The Nifty closed up 0.8 percent at a record high, led by banks and IT, while "
            "midcaps lagged and the rupee was flat against the dollar. Crude slipped and gold "
            "held steady ahead of the Fed meeting on Wednesday.")
    pieces = indicator.caption_pieces(text)
    assert len(pieces) >= 2
    assert " ".join(pieces) == " ".join(text.split())
    font = indicator._fonts()
    assert all(len(indicator.wrap_lines(p, font, indicator._TEXT_W)) <= 2 for p in pieces)
    assert indicator.caption_pieces("Done.") == ["Done."]
    assert indicator.caption_pieces("   ") == []


def test_reading_time_grows_with_the_words():
    assert audio.reading_seconds("Done.") < audio.reading_seconds("It is 26 degrees and cloudy in Bengaluru today.")


def test_caption_speaker_shows_each_piece_on_the_hud_without_sound(monkeypatch):
    shown = []
    monkeypatch.setattr(audio, "reading_seconds", lambda text: 0.0)
    monkeypatch.setattr(audio.indicator, "set_caption", shown.append)
    monkeypatch.setattr(audio, "play", lambda *a, **k: (_ for _ in ()).throw(AssertionError("made a sound")))
    speaker = audio.CaptionSpeaker()
    speaker.say("First sentence.")
    speaker.say("  ")  # nothing to show
    speaker.say("Second one.")
    speaker.finish()
    assert shown == ["First sentence.", "Second one."] and speaker.spoke


def test_caption_speaker_drops_the_rest_after_stop(monkeypatch):
    shown = []
    monkeypatch.setattr(audio, "reading_seconds", lambda text: 5.0)  # would block if stop were ignored
    monkeypatch.setattr(audio.indicator, "set_caption", shown.append)
    speaker = audio.CaptionSpeaker()
    speaker.say("First.")
    time.sleep(0.1)
    try:
        stop._flag.set()  # the brake, without running other modules' stop handlers
        speaker.say("Never shown.")
        started = time.monotonic()
        speaker.finish()
        assert time.monotonic() - started < 1.0
    finally:
        stop.clear()
    assert shown == ["First."]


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
