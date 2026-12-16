"""Tests for the push-to-talk key logic (jarvis/voice/hotkey.py), with made-up times."""

import pytest

from jarvis.voice.hotkey import DOUBLE_TAP_GAP_SECONDS, TAP_MAX_SECONDS, TAP_TO_TYPE_SECONDS, KeyMachine, TapWatch, key_code


def machine(busy=False):
    return KeyMachine(lambda: busy)


def test_hold_and_release_sends():
    m = machine()
    assert m.down(0.0) == ["start"]
    assert m.down(0.5) == []  # Windows repeats "down" while a key is held
    assert m.up(1.2) == ["send"]
    assert m.state == "idle"


def test_lone_short_tap_cancels_after_the_gap():
    m = machine()
    assert m.down(0.0) == ["start"]
    assert m.up(0.1) == []  # could still become a double-tap
    assert m.poll(0.1 + DOUBLE_TAP_GAP_SECONDS / 2) == []
    assert m.poll(0.1 + DOUBLE_TAP_GAP_SECONDS + 0.01) == ["cancel"]
    assert m.state == "idle"


def test_double_tap_locks_then_tap_sends():
    m = machine()
    m.down(0.0)
    m.up(0.1)
    assert m.down(0.2) == ["lock"]
    assert m.up(0.3) == []
    assert m.poll(5.0) == []  # locked: no timeout while you talk hands-free
    assert m.down(9.0) == ["send"]
    assert m.up(9.1) == []
    assert m.state == "idle"


def test_press_while_busy_stops_and_release_is_ignored():
    m = machine(busy=True)
    assert m.down(0.0) == ["stop"]
    assert m.up(0.1) == []
    assert m.poll(1.0) == []
    assert m.state == "idle"


def test_hold_exactly_tap_max_counts_as_hold():
    m = machine()
    m.down(0.0)
    assert m.up(TAP_MAX_SECONDS) == ["send"]


def test_unknown_key_name_fails_loudly():
    with pytest.raises(SystemExit):
        key_code("banana")
    assert key_code("Right_Alt") == 0xA5
    assert key_code("f13") == 0x7C


# --- Esc twice stops Jarvis (2026-12-16) -------------------------------------
def test_esc_twice_while_busy_stops():
    from jarvis.voice.hotkey import EscWatch

    esc = EscWatch(lambda: True)
    assert esc.down(10.0) is False
    esc.up()
    assert esc.down(10.3) is True  # second press within 0.5 s


def test_esc_twice_too_slowly_or_while_idle_does_nothing():
    from jarvis.voice.hotkey import EscWatch

    slow = EscWatch(lambda: True)
    slow.down(10.0)
    slow.up()
    assert slow.down(10.8) is False  # too far apart
    idle = EscWatch(lambda: False)
    idle.down(10.0)
    idle.up()
    assert idle.down(10.2) is False  # Esc while idle is only your app's


def test_holding_esc_is_not_a_double_press():
    from jarvis.voice.hotkey import EscWatch

    esc = EscWatch(lambda: True)
    assert esc.down(10.0) is False
    assert esc.down(10.05) is False  # Windows' key repeat while held
    assert esc.down(10.1) is False


# --- a talk key used as part of a shortcut (2026-12-16) ----------------------
def test_another_key_while_holding_cancels_the_recording():
    # Right Ctrl + C: a shortcut, not a request. The recording is dropped and
    # the talk key's release afterwards sends nothing.
    m = machine()
    assert m.down(0.0) == ["start"]
    assert m.other_key() == ["cancel"]
    assert m.other_key() == []  # a second letter changes nothing
    assert m.up(0.8) == []
    assert m.state == "idle"


def test_other_keys_do_nothing_when_idle_or_hands_free():
    m = machine()
    assert m.other_key() == []  # ordinary typing while Jarvis is idle
    m.down(0.0); m.up(0.1); m.down(0.2); m.up(0.25)  # double-tap: hands-free
    assert m.state == "locked"
    assert m.other_key() == []  # typing while hands-free keeps the recording
    assert m.state == "locked"


# --- the type key: a clean tap opens the typing box (2026-12-16) -------------
def test_clean_tap_of_the_type_key_opens_typing():
    t = TapWatch(lambda: False)
    t.down(0.0)
    t.down(0.1)  # Windows repeating the key-down
    assert t.up(0.2) is True


def test_type_key_used_in_a_shortcut_or_held_long_does_nothing():
    t = TapWatch(lambda: False)
    t.down(0.0); t.other_key()  # Right Ctrl + C
    assert t.up(0.1) is False
    t.down(1.0)
    assert t.up(1.0 + TAP_TO_TYPE_SECONDS + 0.1) is False  # held: not a tap


def test_type_key_does_nothing_while_jarvis_is_busy():
    t = TapWatch(lambda: True)
    t.down(0.0)
    assert t.up(0.1) is False
