"""
Tests for phase 6, on-screen marks: checking the model's marks argument and
numbering steps (tools/marking.py), the marks' geometry and picture
(voice/marks.py), and that a mark is not left behind (the fade-out thread).
Nothing here opens a window or calls a model.
"""

import queue
from contextlib import contextmanager

import pytest

from jarvis.tools import marking, uia
from jarvis.tools.pointing import Found
from jarvis.voice import marks, pointer, style
from jarvis.voice.marks import Mark

MONITOR = (0, 0, 1920, 1080)
LEFT_MONITOR = (-1920, 0, 0, 1080)


# --- the model's argument ---------------------------------------------------------
def test_parse_marks_reads_kind_target_label_and_defaults_to_highlight():
    specs = marking.parse_marks([
        {"target": "Insert tab", "kind": "step", "label": "first"},
        {"target": "  Table button ", "kind": "STEP"},
        {"target": "Save"},
    ])
    assert specs == [("step", "Insert tab", "first"), ("step", "Table button", ""), ("highlight", "Save", "")]


@pytest.mark.parametrize("raw, words", [
    ([], "non-empty"),
    ("the save button", "non-empty"),
    ([{"target": f"b{i}", "kind": "highlight"} for i in range(7)], "at most 6"),
    (["Save"], "must be an object"),
    ([{"kind": "arrow"}], "no target"),
    ([{"target": "Save", "kind": "circle"}], "highlight, arrow, step"),
])
def test_parse_marks_rejects_bad_arguments_with_a_fixable_message(raw, words):
    with pytest.raises(ValueError, match=words):
        marking.parse_marks(raw)


def _control_found(name, box):
    control = uia.Control(name, "button", box)
    x, y = control.centre
    return Found(x, y, name, f"'{name}' (button)", control)


def test_build_marks_boxes_controls_rings_sight_spots_and_numbers_steps_without_gaps():
    specs = [("step", "Insert", ""), ("step", "Ghost", ""), ("step", "Table", "then this"), ("arrow", "Save", "")]
    found = [
        _control_found("Insert", (100, 10, 160, 40)),
        None,  # not on screen
        Found(500, 300, "Table", "'Table', found by looking at the screen", None),
        _control_found("Save", (10, 10, 40, 40)),
    ]
    mark_list, marked, missing = marking.build_marks(specs, found)
    assert missing == ["Ghost"]
    assert [m.number for m in mark_list] == [1, 2, None]  # Table is step 2, not 3
    assert mark_list[0] == Mark("step", (100, 10, 160, 40), True, "", 1)
    half = marking.SIGHT_HALF
    assert mark_list[1] == Mark("step", (500 - half, 300 - half, 500 + half, 300 + half), False, "then this", 2)
    assert marked[0].startswith("step 1: 'Insert'") and marked[2].startswith("arrow: 'Save'")


# --- geometry -----------------------------------------------------------------------
def test_outline_is_a_box_for_known_edges_and_a_ring_for_a_guessed_spot():
    shape, rect = marks.outline_shape(Mark("highlight", (100, 100, 200, 140), True), 1.0)
    assert shape == "box" and rect == (96, 96, 204, 144)  # 4 px outside, so it never covers the text
    shape, rect = marks.outline_shape(Mark("highlight", (470, 270, 530, 330), False), 1.5)
    assert shape == "ring" and rect == (464.0, 264.0, 536.0, 336.0)  # radius 30 + 4 * 1.5


@pytest.mark.parametrize("target, signs", [
    ((100, 100), (1, 1)),  # top left: the tail comes from the lower right
    ((1800, 100), (-1, 1)),
    ((100, 1000), (1, -1)),
    ((1800, 1000), (-1, -1)),
])
def test_arrow_tail_always_points_toward_the_middle_of_the_monitor(target, signs):
    dx, dy = marks.arrow_direction(target, MONITOR)
    assert (dx > 0) == (signs[0] > 0) and (dy > 0) == (signs[1] > 0)
    assert abs(dx * dx + dy * dy - 1) < 1e-9  # a unit vector


def test_arrow_tip_sits_just_outside_the_box_and_the_tail_further_out():
    mark = Mark("arrow", (100, 100, 200, 140), True)
    (tip_x, tip_y), (tail_x, tail_y) = marks.arrow_ends(mark, MONITOR, 1.0)
    assert not (100 <= tip_x <= 200 and 100 <= tip_y <= 140)  # outside the box
    assert tip_x - 200 < 12 or tip_y - 140 < 12  # but close to it
    assert tail_x > tip_x and tail_y > tip_y  # further toward the middle


def test_keep_on_shifts_a_rectangle_back_onto_its_monitor():
    assert marks.keep_on(1900, -5, 100, 30, MONITOR) == (1820, 0)
    assert marks.keep_on(-50, 500, 100, 30, LEFT_MONITOR) == (-100, 500)


# --- the picture --------------------------------------------------------------------
def test_render_covers_every_mark_and_reports_where_the_picture_goes():
    mark_list = [
        Mark("highlight", (100, 100, 200, 140), True, "Save"),
        Mark("arrow", (1500, 800, 1560, 830), True, "here"),
        Mark("step", (600, 400, 700, 430), True, "", 1),
    ]
    image, (left, top) = marks.render(mark_list, [(MONITOR, 1.0)] * 3)
    assert image.mode == "RGBA"
    assert left <= 96 and top <= 96 - 20  # the Save label sits above the box
    tip, tail = marks.arrow_ends(mark_list[1], MONITOR, 1.0)
    for x, y in (tip, tail):  # the arrow (coming from the upper left here) is all in the picture
        assert left <= x < left + image.width and top <= y < top + image.height
    # The box line is drawn (opaque cyan: lots of blue and green, little red) and the inside is
    # left fully see-through. (Since the Amber hand design, 2026-12-10: the old faint wash tinted the very
    # control Jarvis was pointing at, so highlights are outline-only.)
    r, g, b, a = image.getpixel((round(97.5 - left), round(120 - top)))
    assert a > 200 and b > 200 and g > 150 and r < 120
    assert image.getpixel((150 - left, 120 - top))[3] == 0
    # Far from every mark, the picture is see-through.
    assert image.getpixel((1000 - left, 200 - top))[3] == 0


def test_render_draws_bigger_on_a_scaled_monitor():
    small, _ = marks.render([Mark("arrow", (500, 500, 540, 520), True)], [(MONITOR, 1.0)])
    big, _ = marks.render([Mark("arrow", (500, 500, 540, 520), True)], [(MONITOR, 1.5)])
    assert big.width > small.width * 1.3


def test_render_keeps_a_corner_badge_on_screen():
    # A step on a control in the very top-left corner of the left monitor.
    image, (left, top) = marks.render([Mark("step", (-1920, 0, -1880, 30), True, "", 1)], [(LEFT_MONITOR, 1.0)])
    # The badge (radius 13) is pushed fully onto the monitor: its centre is 13 px in from both edges.
    r, g, b, a = image.getpixel((-1920 + 13 - left, 13 - top))
    assert a == 255 and (r, g, b) != (0, 0, 0)
    # Without the push its centre would be at the corner itself, half off screen.
    assert image.getpixel((-1920 + 1 - left, 1 - top))[3] < 255


def test_render_refuses_unknown_kinds_and_unnumbered_steps():
    with pytest.raises(ValueError, match="unknown mark kind"):
        marks.render([Mark("circle", (0, 0, 10, 10), True)], [(MONITOR, 1.0)])
    with pytest.raises(ValueError, match="needs its number"):
        marks.render([Mark("step", (0, 0, 10, 10), True)], [(MONITOR, 1.0)])


def test_marks_and_pointer_share_one_accent():
    # Both come from style.py now, so they cannot drift apart; this guards against
    # someone re-adding a local colour constant in one file.
    assert marks.ACCENT == pointer.ACCENT == style.ACCENT



# --- fading out ---------------------------------------------------------------------
def test_fade_level_is_not_gone_on_the_first_fade_in_frame():
    # Regression: opacity 0 at the moment marks appear once read as "faded out" and hid them.
    assert pointer.fade_level(10.0, 10.0, None) == (0.0, True, False)
    alpha, changing, gone = pointer.fade_level(11.0, 10.0, None)  # well after the fade-in
    assert (alpha, changing, gone) == (1.0, False, False)
    alpha, changing, gone = pointer.fade_level(20.0 + pointer.FADE_OUT_SECONDS / 2, 10.0, 20.0)
    assert 0 < alpha < 1 and changing and not gone
    assert pointer.fade_level(20.0 + pointer.FADE_OUT_SECONDS, 10.0, 20.0) == (0.0, False, True)


def test_marks_fade_on_a_mouse_press(monkeypatch):
    presses: queue.Queue = queue.Queue()
    presses.put(("down", (5, 5)))

    @contextmanager
    def fake_clicks():
        yield presses

    cleared = []
    monkeypatch.setattr(marking, "mouse_clicks", fake_clicks)
    monkeypatch.setattr(marking.pointer, "clear_marks", cleared.append)
    marking._fade_later(7)
    assert cleared == [7]


def test_marks_still_fade_when_the_mouse_hook_cannot_start(monkeypatch):
    @contextmanager
    def broken_clicks():
        raise OSError("no hook")
        yield  # never reached; makes this a generator

    cleared = []
    monkeypatch.setattr(marking, "mouse_clicks", broken_clicks)
    monkeypatch.setattr(marking.pointer, "clear_marks", cleared.append)
    monkeypatch.setattr(marking, "MARK_SECONDS", 0.05)
    marking._fade_later(3)
    assert cleared == [3]


def test_mark_screen_shows_found_marks_and_reports_missing_ones(monkeypatch):
    spots = {"Save": _control_found("Save", (10, 10, 40, 40)), "Ghost": None}
    shown = []
    monkeypatch.setattr(marking.pointing, "read_window", lambda: None)
    monkeypatch.setattr(marking.pointing, "find_in", lambda window, target: spots[target])
    monkeypatch.setattr(marking.pointer, "show_marks", lambda m: shown.append(m) or 11)
    monkeypatch.setattr(marking, "_fade_later", lambda token: None)
    reply = marking.mark_screen([{"target": "Save", "kind": "highlight"}, {"target": "Ghost", "kind": "arrow"}])
    assert len(shown) == 1 and [m.kind for m in shown[0]] == ["highlight"]
    assert "Couldn't find: Ghost" in reply and "never read out coordinates" in reply

    shown.clear()
    reply = marking.mark_screen([{"target": "Ghost", "kind": "arrow"}])
    assert shown == [] and reply.startswith("Couldn't find any")
