"""
Tests for phase 3, the pointing cursor: the control list (tools/uia.py),
reading the models' replies and turning screenshot pixels into screen
pixels (tools/pointing.py), and the cursor's flight maths (voice/pointer.py).
Nothing here opens a window or calls a model.
"""

import math
import types

import pytest

from jarvis.tools import pointing, uia
from jarvis.voice import pointer

WINDOW = (0, 0, 1200, 900)
BUTTON, TEXT, PANE, TAB = 50000, 50020, 50033, 50019


# --- the control list ---------------------------------------------------------
def test_trim_keeps_only_named_visible_targets_in_reading_order():
    raw = [
        ("Save", BUTTON, (10, 10, 60, 40)),
        ("", BUTTON, (70, 10, 120, 40)),  # no name: nothing to say
        ("Body", PANE, (0, 0, 1200, 900)),  # layout, never a target
        ("Off screen", BUTTON, (1300, 10, 1350, 40)),  # outside the window
        ("Insert", TAB, (200, 5, 260, 30)),
        ("Save", BUTTON, (10, 10, 60, 40)),  # exact duplicate
        ("  Font\n  size ", TEXT, (100, 300, 200, 320)),
    ]
    controls = uia.trim(raw, WINDOW)
    assert [c.name for c in controls] == ["Insert", "Save", "Font size"]  # top to bottom
    assert controls[1].kind == "button" and controls[1].centre == (35, 25)


def test_trim_cuts_long_names_and_clips_boxes_to_the_window():
    (control,) = uia.trim([("x" * 100, BUTTON, (-50, -50, 40, 40))], WINDOW)
    assert len(control.name) == uia.MAX_NAME and control.name.endswith("...")
    assert control.box == (0, 0, 40, 40)


def test_trim_keeps_clickable_things_first_when_over_the_cap():
    raw = [(f"label {i}", TEXT, (0, i * 10, 50, i * 10 + 8)) for i in range(5)]
    raw.append(("OK", BUTTON, (0, 800, 50, 830)))  # last in UIA's order
    controls = uia.trim(raw, WINDOW, limit=3)
    assert "OK" in [c.name for c in controls]
    assert len(controls) == 3


def test_format_list_numbers_controls_with_kind_and_place():
    window = uia.Window("Notepad", WINDOW, uia.trim(
        [("Save", BUTTON, (10, 10, 60, 40)), ("Status", TEXT, (1000, 850, 1150, 880))], WINDOW))
    assert uia.format_list(window).splitlines() == ["1. Save [button] top left", "2. Status [text] bottom right"]
    assert uia.where((600, 450), WINDOW) == "middle"
    assert uia.where((600, 20), WINDOW) == "top"


# --- reading the models' replies ---------------------------------------------
def test_an_exact_name_needs_no_model(monkeypatch):
    monkeypatch.setattr(pointing.llm, "complete", lambda *a, **k: "1")
    control = lambda name: types.SimpleNamespace(name=name)
    window = types.SimpleNamespace(title="Instagram", controls=[control("Audio"), control("Audio is muted")])
    monkeypatch.setattr(pointing.uia, "format_list", lambda window: "")
    assert pointing._pick("audio is muted", window).name == "Audio is muted"
    assert pointing._pick("the sound", window).name == "Audio"  # the model's choice
    window.controls.append(control("Audio is muted"))  # two of them: the model decides
    assert pointing._pick("audio is muted", window).name == "Audio"


def test_parse_choice():
    assert pointing.parse_choice("7", 10) == 7
    assert pointing.parse_choice("Number 3.", 10) == 3
    assert pointing.parse_choice("0", 10) is None  # "none of them"
    with pytest.raises(RuntimeError):
        pointing.parse_choice("12", 5)  # not on the list
    with pytest.raises(RuntimeError):
        pointing.parse_choice("the save button", 5)  # no number at all


def test_parse_point():
    assert pointing.parse_point('{"x": 512, "y": 300}') == (512, 300)
    assert pointing.parse_point('```json\n{"x": 10.5, "y": 20}\n```') == (10.5, 20)
    assert pointing.parse_point('{"x": null, "y": null}') is None
    with pytest.raises(RuntimeError):
        pointing.parse_point("It's at the top left.")
    with pytest.raises(RuntimeError):
        pointing.parse_point('{"x": "left", "y": 3}')


# --- screenshot pixels to screen pixels, two monitors at different scales ----------
def test_image_to_screen_on_two_monitors():
    left_100 = (0, 0, 1920, 1080)  # 100% scaling
    right_150 = (1920, 0, 4800, 1620)  # 150%: 2880 x 1620 real pixels, to the right
    shrunk = (1280, 720)  # what the image model sees, for both
    assert pointing.image_to_screen(640, 360, shrunk, left_100) == (960, 540)
    assert pointing.image_to_screen(640, 360, shrunk, right_150) == (3360, 810)
    assert pointing.image_to_screen(0, 0, shrunk, right_150) == (1920, 0)
    # A point past the image's edge stays on that monitor.
    assert pointing.image_to_screen(5000, -40, shrunk, right_150) == (4799, 0)


# --- the cursor's flight -----------------------------------------------------------
def test_ease_leaves_fast_and_lands_gently():
    assert pointer.ease(0) == 0 and pointer.ease(1) == 1
    assert pointer.ease(0.5) > 0.8  # most of the way there by half time: no hesitation at the start
    assert 1 - pointer.ease(0.95) < 0.001  # nearly still for the last few frames: a soft landing
    values = [pointer.ease(i / 20) for i in range(21)]
    assert values == sorted(values)  # never goes backwards


def test_curve_starts_and_ends_on_target_and_bows_upward():
    start, end = (100, 500), (900, 500)
    assert pointer.curve(start, end, 0) == start
    assert pointer.curve(start, end, 1) == end
    x, y = pointer.curve(start, end, 0.5)
    assert x == pytest.approx(500) and y < 500 - 50  # above the straight line
    # Flying right-to-left also bows upward.
    assert pointer.curve(end, start, 0.5)[1] < 500


def test_flight_time_grows_with_distance_but_stays_short():
    assert pointer.flight_seconds((0, 0), (10, 0)) == pytest.approx(0.1208, abs=1e-4)
    assert pointer.flight_seconds((0, 0), (3840, 1080)) == 0.25


def test_label_flips_near_the_monitor_edges():
    monitor = (1920, 0, 3840, 1080)
    assert pointer.label_side((2500, 500), (100, 50), monitor) == (False, False)
    assert pointer.label_side((3800, 500), (100, 50), monitor) == (True, False)
    assert pointer.label_side((2500, 1060), (100, 50), monitor) == (False, True)


def test_render_scales_with_the_monitor_and_keeps_the_tip_inside():
    small, tip = pointer.render("Save", 1.0)
    big, _ = pointer.render("Save", 1.5)
    assert math.isclose(big.size[0] / small.size[0], 1.5, rel_tol=0.1)
    assert 0 < tip[0] < small.size[0] and 0 < tip[1] < small.size[1]
    flipped, flipped_tip = pointer.render("Save", 1.0, flip_x=True, flip_y=True)
    assert flipped_tip[0] > tip[0] and flipped_tip[1] > tip[1]  # label now left of and above the tip
    assert small.getpixel(tip)[3] > 0  # the tip itself is drawn, not see-through


def test_the_label_opens_after_landing_and_ends_at_rest():
    from PIL import ImageStat

    picture = pointer.Picture("Save", 1.0)
    flying, opening, rest = (ImageStat.Stat(picture.frame(t).getchannel("A")).sum[0] for t in (0.0, 0.5, 1.0))
    assert flying < opening < rest  # the arrow alone, then the label growing, then all of it
    assert picture.frame(0.5).size == picture.size


def test_both_cursors_are_the_same_arrow():
    from jarvis.voice import jarvis_cursor

    for size in (32, 48, 64):
        image, spot = jarvis_cursor.draw_arrow(size), jarvis_cursor.hotspot(size)
        assert image.size == (size, size) and image.getpixel((spot + 2, spot + 2))[3] == 255  # solid just inside the tip


def test_cursor_modules_leave_other_modules_windows_calls_working():
    # Regression: pointer.py once set GetMonitorInfoW's signature on the shared
    # ctypes.windll.user32, which broke screen.py's call to the same function.
    from jarvis.tools import screen

    left, top, right, bottom = screen.front_monitor_box()
    assert right > left and bottom > top


def test_find_by_sight_asks_the_pointing_model_not_the_brain(monkeypatch):
    # Placing a point has its own model setting (config.POINT_MODEL).
    from PIL import Image
    from jarvis import config
    monkeypatch.setattr(config, "POINT_MODEL", "point-model")
    monkeypatch.setattr(config, "JARVIS_MODEL", "brain-model")
    monkeypatch.setattr(pointing, "front_monitor_box", lambda: (0, 0, 200, 100))
    monkeypatch.setattr(pointing.ImageGrab, "grab", lambda **kw: Image.new("RGB", (200, 100)))
    asked = {}

    def fake_complete(session, **body):
        asked["model"] = body["model"]
        return '{"x": 50, "y": 50}'

    monkeypatch.setattr(pointing.llm, "complete", fake_complete)
    assert pointing.find_by_sight("the save button") == (50, 50)
    assert asked["model"] == "point-model"
