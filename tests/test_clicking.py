"""
Tests for phase 4, the cursor on Jarvis's own actions: the consent check,
how a control is "clicked" without the mouse, where the cursor goes for
typing (tools/clicking.py, tools/uia.py). Nothing here clicks or opens a window.
"""

from jarvis import brain
from jarvis.tools import clicking, uia
from jarvis.tools.pointing import Found
from jarvis.tools.uia import EXPAND, INVOKE, SELECT, TOGGLE


def test_risky_clicks_need_a_yes():
    assert clicking.needs_yes("Send") == "send"
    assert clicking.needs_yes("Save", "the Delete button") == "delete"  # what was asked for counts too
    assert clicking.needs_yes("Place order") == "order"
    assert clicking.needs_yes("Sign out") == "sign out"
    assert clicking.needs_yes("Save") is None
    assert clicking.needs_yes("Sender", "Postcode", "Ordered list") is None  # whole words only


def test_choose_action_picks_the_right_way_to_click():
    assert uia.choose_action("button", {INVOKE}) == "press"
    assert uia.choose_action("check box", {TOGGLE}) == "toggle"
    assert uia.choose_action("tab", {SELECT}) == "select"
    assert uia.choose_action("menu item", {EXPAND}) == "expand"
    assert uia.choose_action("drop-down", {INVOKE, EXPAND}) == "expand"  # opening the list is the click
    assert uia.choose_action("button", {INVOKE, EXPAND}) == "press"
    assert uia.choose_action("text box", set()) == "focus"
    assert uia.choose_action("image", set()) is None  # nothing to call: the real mouse clicks


def test_trim_keeps_each_controls_live_element():
    element = object()
    (control,) = uia.trim([("Save", 50000, (10, 10, 60, 40), element)], (0, 0, 800, 600))
    assert control.element is element
    assert control == uia.Control("Save", "button", (10, 10, 60, 40), 1)  # element isn't part of equality


def test_focus_point_for_small_and_big_fields():
    assert clicking.focus_point((100, 100, 400, 130)) == (250, 115)  # a search box: its middle
    assert clicking.focus_point((0, 80, 1900, 1000)) == (24, 104)  # a whole document: near its start


# --- switches: "turn on" means on, not "flip it" ----------------------------------
class _Switch:
    """A pretend UIA toggle pattern. `states` is the order pressing it goes through; `stuck` ignores presses."""

    def __init__(self, state, states=(0, 1), stuck=False):
        self.CurrentToggleState, self.states, self.stuck, self.presses = state, states, stuck, 0

    def Toggle(self):  # noqa: N802 (Windows' name)
        self.presses += 1
        if not self.stuck:
            self.CurrentToggleState = self.states[(self.states.index(self.CurrentToggleState) + 1) % len(self.states)]


def test_a_switch_that_is_already_right_is_not_pressed():
    switch = _Switch(1)
    assert uia._set_switch(switch, "on") == "already on"
    assert switch.presses == 0 and switch.CurrentToggleState == 1


def test_a_switch_is_pressed_until_it_is_the_way_you_asked():
    assert uia._set_switch(_Switch(0), "on") == "turned on"
    assert uia._set_switch(_Switch(1), "off") == "turned off"
    half = _Switch(1, states=(0, 1, 2))  # on -> half -> off
    assert uia._set_switch(half, "off") == "turned off" and half.presses == 2


def test_a_switch_that_will_not_move_is_pressed_once_and_reported():
    switch = _Switch(0, stuck=True)
    assert uia._set_switch(switch, "on") == "pressed, but it isn't on"
    assert switch.presses == 1


def _found_control(monkeypatch, how, covered=None):
    """clicking.click() with a found control: uia.act answers `how`, and `covered` lies on top. Returns the mouse clicks."""
    control = uia.Control("Bluetooth", "switch", (0, 0, 20, 20))
    monkeypatch.setattr(clicking, "_find", lambda target, number: Found(10, 10, "Bluetooth", "'Bluetooth' (switch)", control, 7))
    monkeypatch.setattr(clicking.uia, "act", lambda control, want=None: how)
    monkeypatch.setattr(clicking, "_covered_by", lambda x, y, hwnd: covered)
    monkeypatch.setattr(clicking, "_settle", lambda title: None)
    monkeypatch.setattr(clicking, "front_window_title", lambda: "Settings")
    for name in ("DRY_RUN", "BACKGROUND", "CURSOR_SHOW_ACTIONS"):
        monkeypatch.setattr(clicking.config, name, False)
    clicks = []
    monkeypatch.setattr(clicking, "_mouse_click", lambda x, y: clicks.append((x, y)))
    return clicks


def _spoken(result):
    call = {"function": {"name": "click", "arguments": '{"target": "Bluetooth", "finishes": true}'}}
    return brain._finished([call], [result])


def test_what_you_are_told_matches_what_the_switch_did(monkeypatch):
    _found_control(monkeypatch, "turned on")
    assert _spoken(clicking.click("Bluetooth", want="on")) == "Done."
    _found_control(monkeypatch, "already on")
    assert _spoken(clicking.click("Bluetooth", want="on")) == "It's already on."
    # Not where you wanted it, or can't be read: never a "Done", the model takes over.
    _found_control(monkeypatch, "pressed, but it isn't on")
    assert _spoken(clicking.click("Bluetooth", want="on")) is None
    _found_control(monkeypatch, "pressed")
    assert _spoken(clicking.click("Bluetooth", want="on")) is None


def test_the_mouse_never_clicks_a_window_lying_on_top(monkeypatch):
    clicks = _found_control(monkeypatch, None, covered="WhatsApp")
    result = clicking.click("Bluetooth")
    assert clicks == [] and "'WhatsApp' is on top of it" in result and _spoken(result) is None
    clicks = _found_control(monkeypatch, None)
    assert clicking.click("Bluetooth").startswith("Done") and clicks == [(10, 10)]
