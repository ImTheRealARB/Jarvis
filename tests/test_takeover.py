"""
takeover.py: your own mouse or keyboard stops Jarvis while it acts for you.
The rule is pure logic; the Guard's Windows hooks are checked live.
"""

import pytest

takeover = pytest.importorskip("jarvis.voice.takeover")


def test_a_real_mouse_move_counts_only_past_the_threshold():
    rule = takeover.Rule((500, 500))
    assert not rule.mouse_move(510, 505, injected=False)  # a nudge
    assert rule.mouse_move(500 + takeover.MOVE_PX, 500, injected=False)


def test_input_sent_by_a_program_never_counts():
    rule = takeover.Rule((500, 500))
    assert not rule.mouse_move(900, 900, injected=True)
    assert not rule.press(injected=True)
    assert rule.press(injected=False)


def test_only_tools_that_drive_mouse_and_keyboard_arm_it():
    assert {"click", "type_text", "press_keys", "draw_in_excalidraw", "browser_tabs"} == set(takeover.ACTING_TOOLS)


def test_stop_reason_is_kept_until_the_next_request():
    from jarvis import stop

    stop.stop_everything("you took over (mouse moved)")
    assert stop.requested() and stop.reason() == "you took over (mouse moved)"
    stop.clear()
    assert not stop.requested() and stop.reason() == ""
