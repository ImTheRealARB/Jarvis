"""The running timer on the notch, the cards tools show, and the display's small sums."""

import datetime

import pytest

from jarvis import glance, instant
from jarvis.tools import basic, reminders

indicator = pytest.importorskip("jarvis.voice.indicator")


@pytest.fixture
def cards(monkeypatch):
    shown = []
    monkeypatch.setattr(glance, "_sink", shown.append)
    return shown


@pytest.fixture
def timers(tmp_path, monkeypatch, cards):
    monkeypatch.setattr(reminders, "_FILE", tmp_path / "reminders.json")
    return cards


def test_the_next_timer_is_the_one_on_the_notch(timers):
    assert reminders.live() is None and reminders.time_left() == "No timer is running."
    reminders.set_timer(600, "Pasta")
    reminders.set_timer(90)
    reminders.set_reminder("call home", (reminders._now() + datetime.timedelta(hours=1)).isoformat())
    left, total, more = reminders.live()
    assert 88 < left <= 90 and total == 90 and more == 1  # the reminder isn't counted
    assert instant.match("how long is left", {"time_left"}).confirmation(reminders.time_left()) is not None
    assert [(c.value, c.label) for c in timers] == [("10:00", "Pasta"), ("1:30", "Timer")]


def test_a_timer_saved_by_an_older_jarvis_still_counts_down(timers):
    reminders._add("timer", reminders._now() + datetime.timedelta(seconds=30), "Old")
    left, total, _ = reminders.live()
    assert 0 < left <= total


def test_the_clock_and_the_date_have_cards(cards):
    basic.get_time()
    basic.get_date()
    assert [c.icon for c in cards] == ["clock", "calendar"]


@pytest.mark.parametrize("seconds, face", [(300, "5:00"), (299.2, "5:00"), (59, "0:59"), (0, "0:00"), (3661, "1:01:01")])
def test_clock_face(seconds, face):
    assert indicator.clock_face(seconds) == face


def test_a_throw_glides_on_in_its_direction():
    assert 250 < indicator.thrown_to(100, 2000) < 350
    assert -100 < indicator.thrown_to(100, -1000) < 100
    assert indicator.thrown_to(5, 0) == 5


def test_a_card_belongs_to_one_request():
    indicator.set_state("thinking")
    indicator.set_glance(glance.Glance("30%", label="Volume", level=0.3, icon="volume"))
    indicator.glance_says_it_all()
    snap = indicator._snapshot()
    assert snap.glance.value == "30%" and snap.glance_alone
    indicator.set_state("idle")
    indicator.set_state("thinking")  # the next request
    assert indicator._snapshot().glance is None
    indicator.set_state("idle")
