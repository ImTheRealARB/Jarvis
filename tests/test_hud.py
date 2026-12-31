"""
Tests for the on-screen display: what it says in each state (hud.layout_card),
where a click lands (hud.element_at), that it draws, and the messages other
threads send it (indicator.py). Nothing here opens a window.
"""

import math
import time

import numpy as np
import pytest

from jarvis.glance import Glance
from jarvis.llm import ModelError
from jarvis.voice import hud, indicator, listener, trouble

NOW = 1000.0
LONG = " ".join(f"Sentence number {i} of a long answer with some detail." for i in range(1, 21))


def _card(state, **facts):
    facts.setdefault("reply_until", NOW + 10)
    return hud.layout_card(hud.Snapshot(state, **facts), NOW)


@pytest.fixture(autouse=True)
def clean_overlay():
    """Each test starts and ends with an idle, empty overlay."""
    def reset():
        indicator.set_state("idle")
        indicator.set_reply("")
        indicator.set_status("")
        indicator.clear_notice()

    reset()
    yield
    reset()


# --- what it says ------------------------------------------------------------------------
def test_listening_shows_your_words_and_nothing_else():
    card = _card("listening", status="Listening", caption="open spo")
    assert (card.title, card.lines, card.voice) == ("", ("open spo",), "you")
    # Before you speak there are no words yet, so it says what it is doing.
    assert _card("listening", status="Listening").title == "Listening"
    # Anything unusual is said too; the old layout dropped these two.
    assert _card("listening", status="Loading speech...").title == "Loading speech..."
    assert _card("listening", status="Hands-free. Tap Right Alt to send", caption="open").foot.startswith("Hands-free")


def test_thinking_lists_finished_steps_and_no_seconds():
    card = _card("thinking", status="Reading weather.com", caption="weather?", thinking_started=NOW - 2.4,
                 steps=("Searching the web",))
    assert (card.title, card.timer) == ("Reading weather.com", "")
    assert card.steps == ("Searching the web",) and card.lines == () and card.stop
    # Until there is a step to show, your question stands there instead, muted.
    first = _card("thinking", status="Thinking", caption="weather?", thinking_started=NOW)
    assert first.lines == ("weather?",) and first.voice == "muted"


def test_a_long_reply_is_kept_whole_and_scrolls():
    card = _card("idle", reply=LONG)
    assert " ".join(card.lines) == LONG  # nothing is cut off any more
    assert hud.visible_lines(card) == hud.MAX_LINES and hud.max_scroll(card) > 0
    assert hud.shape_for(card).height < hud.CH - hud.SHADOW_BOTTOM  # and it fits in the window
    assert hud.max_scroll(_card("idle", reply="Short.")) == 0


def test_a_reply_stays_until_read_then_goes():
    snap = hud.Snapshot("idle", reply="Excalidraw's open.", reply_until=NOW + 2)
    assert hud.layout_card(snap, NOW).copy
    assert hud.layout_card(snap, NOW + 2.1) is None


def test_a_question_gets_yes_and_no_buttons():
    for state in ("replying", "listening", "idle"):
        assert _card(state, reply='Shall I click "Send"?', asking=True).buttons == ("yes", "no")
    assert _card("idle", reply="Done.").buttons == ()


def test_line_breaks_in_a_reply_are_kept():
    assert hud.wrap("Eggs\nMilk\n\nBread", "body", 400) == ("Eggs", "Milk", "", "Bread")


@pytest.mark.parametrize("text", [LONG, "https://example.com/" + "a" * 300, "one", "a  b", "नमस्ते दुनिया " * 20])
def test_wrapped_lines_fit_and_lose_nothing(text):
    spans = hud.wrap_spans(text, "body", 300)
    assert "".join(text[a:b] for a, b in spans) == text
    assert all(hud.width_of(text[a:b].rstrip(), "body") <= 300 for a, b in spans)


# --- where a click lands ---------------------------------------------------------------------
def test_the_resting_notch_offers_talk_type_and_settings():
    card = hud.Card(kind="controls", keys=("Right Alt", "Right Ctrl"))
    look = hud.look_for(card, "idle")
    for name, x0, y0, x1, y1 in hud.regions(look, card):
        assert hud.element_at(look, (x0 + x1) / 2, (y0 + y1) / 2) == name
    assert [r[0] for r in hud.regions(look, card)] == ["mic", "keys", "gear"]
    assert hud.element_at(look, *hud.lead_point(look)) in ("mic", "orb")  # both talk
    assert hud.element_at(look, 5, hud.CH - 5) is None  # see-through: the click goes to the app below
    # The sliver, before it has opened: clicking it talks.
    small = hud.look_for(None, "idle")
    x, y = hud.lead_point(small)
    assert hud.element_at(small, x, y) == "orb" and hud.element_at(small, x, y + 40) is None


def test_every_button_can_be_clicked_and_stays_inside_the_plate():
    cards = [
        _card("replying", reply='Shall I click "Send"?', asking=True),
        _card("idle", reply=LONG),
        _card("idle", notice=hud.Notice("No connection", "Check it.", buttons=("retry", "log")), notice_until=NOW + 5),
    ]
    for card in cards:
        look = hud.look_for(card, "idle")
        left, top, right, bottom = hud.plate_box(look)
        for name, x0, y0, x1, y1 in hud.regions(look, card):
            assert hud.element_at(look, (x0 + x1) / 2, (y0 + y1) / 2) == name
            assert left < x0 and x1 < right and top < y0 and y1 < bottom, name


def test_send_shows_only_with_text():
    def names(text):
        card = hud.Card(kind="input", text=text, caret=len(text))
        return [r[0] for r in hud.regions(hud.look_for(card, "idle"), card)]

    assert names("hello") == ["send"] and names("  ") == []


def test_a_long_typed_text_wraps_instead_of_running_out_of_the_box():
    one = hud.shape_for(hud.Card(kind="input", text="hi")).height
    many = hud.shape_for(hud.Card(kind="input", text=LONG)).height
    assert one == hud.FIELD_H and many == hud.FIELD_H + 3 * hud.FIELD_LINE  # four lines at most


# --- drawing --------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1.0, 1.25, 1.5, 2.0])
def test_every_state_draws_at_every_screen_scale(k):
    cards = {
        "idle": None,
        "listening": _card("listening", caption="open spotify"),
        "thinking": _card("thinking", status="Searching", thinking_started=NOW, steps=("Opened Brave",)),
        "replying": _card("replying", reply=LONG),
        "stopped": _card("stopped", caption="Stopped: you took over"),
    }
    try:
        for mode, card in cards.items():
            alpha = np.asarray(hud.render_preview(mode, card, k=k))[..., 3]
            assert alpha.shape == (round(hud.CH * k), round(hud.CW * k))
            look = hud.look_for(card, mode)
            x, y = hud.lead_point(look)
            assert alpha[int(y * k), int(x * k)] > 200  # the notch is solid
            assert alpha[0, int(hud.CX * k)] == 255  # and touches the edge of the screen
            assert alpha[-1, 0] == 0  # the corner is see-through
    finally:
        hud.set_scale(1.0)


def test_frames_are_cheap():
    renderer, meter = hud.Renderer(1.0), hud.Meter()
    look = hud.look_for(_card("thinking", status="Opening excalidraw.com", thinking_started=NOW), "thinking")
    renderer.frame(meter, look)
    times = []
    for _ in range(60):
        started = time.perf_counter()
        meter.advance(1 / 60, 0.5, True, hud.TONES["thinking"])
        renderer.frame(meter, look, 0.5)
        times.append((time.perf_counter() - started) * 1000)
    assert sorted(times)[30] < 3.0  # a 60 fps frame is 16.7 ms; leave most of it free


def test_keeping_the_width_does_not_creep():
    """indicator.py feeds the last width back as at_least, frame after frame: the width must hold still."""
    card = _card("listening", caption="open spotify")
    first = hud.shape_for(card)
    width = first.right - first.left
    for _ in range(100):
        shape = hud.shape_for(card, width)
        width = shape.right - shape.left
    assert shape == first


def test_only_what_changed_is_handed_to_windows():
    """indicator.py shows renderer.dirty and nothing else, so it must cover every changed pixel."""
    renderer, meter = hud.Renderer(1.5), hud.Meter()
    try:
        card = _card("listening", caption="open spotify")
        look = hud.look_for(card, "listening")
        shown = renderer.frame(meter, look, 0.7).copy()
        assert renderer.dirty is not None
        renderer.frame(meter, look, 0.7)
        assert renderer.dirty is None  # nothing moved: nothing to draw
        changes = [(look, 0.7, 0.9), (look, 0.3, 0.9), (hud.look_for(_card("replying", reply="Done."), "replying"), 0.0, 0.0),
                   (hud.look_for(None, "idle"), 0.0, 0.0)]
        for now_look, ring, level in changes:
            for _ in range(5):
                meter.advance(1 / 30, level)
            frame = renderer.frame(meter, now_look, ring)
            x0, y0, x1, y1 = renderer.dirty
            shown[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
            assert np.array_equal(shown, frame)
    finally:
        hud.set_scale(1.0)


def test_a_partly_drawn_frame_equals_a_fresh_one():
    """Moving parts are erased and redrawn on a reused picture: nothing may be left behind."""
    look = hud.look_for(_card("thinking", status="Searching", thinking_started=NOW), "thinking")
    old, meter = hud.Renderer(1.0), hud.Meter()
    old.frame(hud.Meter(), hud.look_for(_card("replying", reply=LONG), "replying"), 0.5)
    for _ in range(9):
        meter.advance(1 / 30, 0.0)
        used = old.frame(meter, look)
    assert np.array_equal(used, hud.Renderer(1.0).frame(meter, look))


def _orb(tone, level=0.0, frames=30, moving=True, k=1.0):
    meter = hud.Meter()
    for _ in range(frames):
        meter.advance(1 / 40, level, moving, hud.TONES[tone])
    return hud.paint_orb(k, meter, hud.TONES[tone])


def test_the_orb_follows_loudness_and_moves_while_working():
    assert _orb("listening", 0.9)[..., :3].sum() > _orb("listening", 0.0)[..., :3].sum() * 1.4  # louder: brighter
    assert not np.array_equal(_orb("thinking", frames=10), _orb("thinking", frames=20))
    assert np.array_equal(_orb("replying", frames=10), _orb("replying", frames=20))  # still: costs nothing


def _run(meter, tone, seconds, level=0.0, gaze=(0.0, 0.0)):
    for _ in range(round(seconds * 60)):
        meter.advance(1 / 60, level, True, hud.TONES[tone], gaze)


def test_working_turns_the_rings_and_afterwards_they_lie_flat_again():
    """And it comes to rest completely: a still orb costs nothing."""
    meter = hud.Meter()
    _run(meter, "thinking", 0.9)
    assert max(abs(math.sin(s)) for s in meter.spins) > 0.3
    _run(meter, "replying", 0.1)
    assert len(meter.waves) == 1 and meter.restless  # done: one ring goes out
    _run(meter, "replying", 3)
    assert not meter.restless
    first = hud.paint_orb(1.0, meter, hud.TONES["replying"])
    _run(meter, "replying", 1)
    assert np.array_equal(first, hud.paint_orb(1.0, meter, hud.TONES["replying"]))


def test_a_syllable_sends_one_ring_out():
    meter = hud.Meter()
    _run(meter, "listening", 0.1)
    _run(meter, "listening", 0.1, level=0.9)
    assert len(meter.waves) == 1
    _run(meter, "listening", 1.0)
    assert meter.waves == ()


def test_a_voice_comes_in_at_the_bottom_of_the_ring():
    """The ring shows the last third of a second: what is heard now is at the bottom, silence is still at the top."""
    meter = hud.Meter()
    _run(meter, "listening", 1.0)
    quiet = hud.paint_orb(2.0, meter, hud.TONES["listening"])
    meter.heard[:4] = 1.0  # a sound, just now
    changed = np.abs(hud.paint_orb(2.0, meter, hud.TONES["listening"]) - quiet).max(axis=2) > 0.05
    assert changed[45:].any() and not changed[:44].any()
    _run(meter, "listening", 0.06, level=1.0)
    assert meter.heard[0] > 0.5 and meter.heard[-1] < 0.05


def test_the_orb_shakes_its_head_when_something_goes_wrong():
    meter = hud.Meter()
    _run(meter, "thinking", 0.5)
    _run(meter, "error", 0.05)
    shaking = hud.paint_orb(1.0, meter, hud.TONES["error"])
    _run(meter, "error", 3)
    assert not np.allclose(shaking, hud.paint_orb(1.0, meter, hud.TONES["error"]), atol=0.05) and not meter.restless


def test_the_orb_leans_towards_the_mouse_and_back():
    meter = hud.Meter()
    _run(meter, "awake", 1, gaze=(1.0, 0.0))
    assert not meter.restless  # the mouse rests on the notch: no need to hurry
    wide = (hud.paint_orb(2.0, meter, hud.TONES["idle"])[..., 3] > 0.35)
    assert wide.any(axis=0).sum() < wide.any(axis=1).sum() - 4  # turned sideways, it is narrower than tall
    _run(meter, "awake", 1)
    assert max(map(abs, meter.lean)) < 0.01


def test_the_orbs_spring_survives_a_stall():
    meter = hud.Meter()
    for _ in range(200):
        meter.advance(5.0, 1.0, True, hud.TONES["listening"])
        assert -1 < meter.swell < 2


def test_the_orb_holds_still_with_reduced_motion():
    assert np.array_equal(_orb("thinking", frames=10, moving=False), _orb("thinking", frames=20, moving=False))
    assert _orb("listening", 0.9, moving=False).sum() > _orb("listening", 0.0, moving=False).sum()  # it still answers the voice


@pytest.mark.parametrize("rate", [30, 144])
def test_the_orb_turns_equally_fast_at_every_frame_rate(rate):
    meter = hud.Meter()
    start = meter.turn
    for _ in range(rate):
        meter.advance(1 / rate, 0.0, True, hud.TONES["thinking"])
    assert meter.turn - start == pytest.approx(hud._TURNING[1], rel=1e-3)


@pytest.mark.parametrize("tone", list(hud.TONES))
@pytest.mark.parametrize("k", [1.0, 1.5, 2.0])
def test_the_orbs_glow_ends_inside_its_patch(tone, k):
    """At its loudest it used to be cut off in a straight line at the patch's edge."""
    orb = _orb(tone, 1.0, k=k)[..., 3]
    assert max(orb[0].max(), orb[-1].max(), orb[:, 0].max(), orb[:, -1].max()) < 1 / 255


@pytest.mark.parametrize("k", [1.0, 1.25, 1.5, 2.25])
def test_the_notch_runs_smoothly_into_the_edge_of_the_screen(k):
    """No gap along the top, wider at the top than below it, and nothing left standing beside the lower corners."""
    try:
        card = _card("listening", caption="open spotify")
        left, _, right, bottom = hud.plate_box(hud.look_for(card, "listening"))
        solid = np.asarray(hud.render_preview("listening", card, k=k))[..., 3] == 255
        widths = [int(row.sum()) for row in solid[:int(bottom * k)]]
        assert widths[0] > (right - left + hud.FLARE) * k
        assert all(a >= b for a, b in zip(widths, widths[1:])), "it only ever gets narrower downwards"
        for row in solid[:int(bottom * k) - 1]:
            on = np.nonzero(row)[0]
            assert on[-1] - on[0] + 1 == len(on), "one piece, no gaps"
    finally:
        hud.set_scale(1.0)


def test_the_timer_digits_all_take_the_same_room():
    assert hud.width_of("1:11", "live") == hud.width_of("8:88", "live")


# --- the messages from other threads -------------------------------------------------------------
def test_statuses_become_finished_steps(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(indicator.time, "monotonic", lambda: clock[0])
    indicator.set_status("Reading old.com")  # left over from the last request
    indicator.set_state("thinking")
    for label, seconds in (("Thinking", 1), ("Searching the web", 2), ("Reading weather.com", 1)):
        indicator.set_status(label)
        clock[0] += seconds
    snap = indicator._snapshot()
    assert snap.steps == ("Searching the web",)  # not "Thinking", not the last request's words
    assert snap.thinking_started == 100.0
    indicator.set_state("idle")
    indicator.set_state("thinking")
    assert indicator._snapshot().steps == ()  # a new request starts with an empty list


def test_an_error_outlives_the_conversation_and_goes_with_the_next():
    indicator.set_state("error")
    indicator.set_notice("Can't reach the model", "Check it.", buttons=("retry",), retry="weather?")
    indicator.set_state("idle")
    card = hud.layout_card(indicator._snapshot(), time.monotonic())
    assert card.title == "Can't reach the model" and card.buttons == ("retry",)
    indicator.set_state("listening")
    assert indicator._snapshot().notice is None


@pytest.mark.parametrize("status, word", [(None, "answering"), (401, "key"), (429, "busy"), (503, "problem"), (400, "accept")])
def test_model_errors_say_what_is_wrong(status, word):
    title, why = trouble.explain(ModelError("x", status=status))
    assert word in title and why


def test_a_bug_is_not_blamed_on_the_internet():
    title, why = trouble.explain(KeyError("choices"))
    assert "inside Jarvis" in title and "KeyError" in why


def test_yes_and_no_show_only_under_the_question_they_answer():
    question = ['Shall I click "Send"?']
    try:
        indicator.set_sources(question=lambda: question[0])
        indicator.set_reply('I read a page first. Shall I click "Send"?')
        snap = indicator._snapshot()
        assert snap.asking and snap.reply_until > time.monotonic() + 50  # it waits a minute, not a few seconds
        indicator.set_state("replying")
        indicator.set_reply("It is 24 degrees.")  # another program's question arrives during this answer
        assert not indicator._snapshot().asking
        indicator.set_reply("")
        indicator.set_state("listening")  # the question was only spoken: now it is shown as well
        assert indicator._snapshot().asking and "Send" in indicator._snapshot().reply
        indicator.dismiss()
        assert indicator._snapshot().reply == ""
        question[0] = None
        assert not indicator._snapshot().asking
    finally:
        indicator.set_sources()


# --- where the notch sits ----------------------------------------------------------------------
def test_every_shape_is_as_wide_to_the_left_as_to_the_right():
    """It rests with the middle of its shape on the middle of the screen, open or closed."""
    glance = Glance("24°", "London", "Light rain", icon="rain")
    cards = [None, hud.Card(kind="controls", keys=("Right Alt", "Right Ctrl")), hud.Card(kind="input", text="hi"),
             hud.Card(kind="live", title="4:59", timer="+1"), hud.Card(glance=glance), hud.Card(glance=Glance("30%", level=0.3)),
             _card("listening", caption="open spotify"), _card("idle", reply=LONG), _card("replying", reply="Send?", asking=True)]
    for card in cards:
        shape = hud.shape_for(card)
        assert shape.left == -shape.right, card


def test_the_controls_have_the_same_room_at_both_ends():
    card = hud.Card(kind="controls", keys=("Right Alt", "Right Ctrl"))
    look = hud.look_for(card, "idle")
    left, _, right, _ = hud.plate_box(look)
    buttons = hud.regions(look, card)
    assert buttons[0][1] - left == pytest.approx(right - buttons[-1][3], abs=1.0)


def test_the_notch_stays_on_the_top_edge():
    area = (0, 40, 1920, 1040)  # a taskbar at the top: the edge is below it
    assert indicator.on_top_edge(900, area, 1.0) == (900, 40)
    assert indicator.on_top_edge(3500, area, 1.0) == (1873, 40)
    assert indicator.on_top_edge(-50, area, 2.0) == (94, 40)


def test_an_open_plate_slides_back_onto_the_screen():
    area, shape = (0, 0, 1920, 1040), hud.shape_for(_card("idle", reply=LONG))
    for x in (30, 960, 1890):
        shifted = x + indicator.sideways(x, shape, area, 1.0)
        assert shifted + shape.left >= 0 and shifted + shape.right <= 1920
    assert indicator.sideways(960, shape, area, 1.0) == 0


# --- pausing -------------------------------------------------------------------------------------
def test_pressing_the_key_while_paused_says_so():
    listener.Listener._say_paused()
    notice = indicator._snapshot().notice
    assert notice.title == "Listening is paused" and not notice.bad and notice.buttons == ("resume",)
