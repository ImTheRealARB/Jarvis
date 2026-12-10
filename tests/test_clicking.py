"""
Tests for phase 4, the cursor on Jarvis's own actions: the consent check,
how a control is "clicked" without the mouse, where the cursor goes for
typing (tools/clicking.py, tools/uia.py). Nothing here clicks or opens a window.
"""

from jarvis.tools import clicking, uia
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
