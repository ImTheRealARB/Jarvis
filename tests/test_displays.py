"""Which screen the notch is on and where it rests (jarvis/voice/displays.py). Nothing here opens a window."""

import json

import pytest

from jarvis.voice import displays
from jarvis.voice.displays import Display, Place

LAPTOP = Display("laptop", "Built-in display", (0, 0, 1920, 1080), (0, 0, 1920, 1024), True)
BENQ = Display("benq", "BenQ", (1920, -3, 3840, 1077), (1920, -3, 3840, 1021), False)


@pytest.fixture(autouse=True)
def own_file(monkeypatch, tmp_path):
    monkeypatch.setattr(displays, "FILE", tmp_path / "data" / "notch.json")


def test_without_a_choice_it_follows_you_in_the_middle():
    assert displays.load() == Place("follow", "center")


def test_an_old_file_with_a_pixel_position_counts_as_no_choice():
    """This is what left the notch 130 px beside the middle."""
    displays.FILE.parent.mkdir()
    displays.FILE.write_text(json.dumps({"x": 2750, "y": -3}), encoding="utf-8")
    assert displays.load() == Place()


def test_a_choice_is_kept():
    displays.save(Place("benq", "left"))
    assert displays.load() == Place("benq", "left")
    with pytest.raises(ValueError):
        displays.save(Place("benq", "bottom"))


def test_the_middle_is_exactly_the_middle():
    assert displays.spot(LAPTOP.work, "center") == (960, 0)
    assert displays.spot(BENQ.work, "center") == (2880, -3)
    assert displays.spot(BENQ.work, "left")[0] - 1920 == 3840 - displays.spot(BENQ.work, "right")[0]


@pytest.mark.parametrize("x, side", [(2750, "center"), (2000, "left"), (3700, "right"), (3100, "center"), (-500, "left")])
def test_letting_go_anywhere_ends_on_a_resting_place(x, side):
    assert displays.nearest_side(x, BENQ.work) == side


def test_the_connected_screens_have_names_and_ids():
    """Asks the real Windows: whatever is plugged in, each screen can be told from the others."""
    screens = displays.connected()
    assert len({s.id for s in screens}) == len(screens) == len({s.name for s in screens})
    assert all(s.name and s.area[2] > s.area[0] for s in screens)
    assert displays.connected() is screens  # nothing changed: not looked up again
    for s in screens:
        assert displays.at((s.area[0] + s.area[2]) / 2, (s.area[1] + s.area[3]) / 2) == s


def test_two_of_the_same_screen_are_numbered(monkeypatch):
    def screen(device, x):
        info = displays._MONITORINFOEX(szDevice=device)
        info.rcMonitor = info.rcWork = displays.wintypes.RECT(x, 0, x + 100, 100)
        return info

    monkeypatch.setattr(displays, "_seen", ((), ()))
    monkeypatch.setattr(displays, "_monitors", lambda: [screen("b", 100), screen("a", 0), screen("c", 200)])
    monkeypatch.setattr(displays, "_names", lambda: {"a": ("1", "Dell"), "b": ("2", "Dell"), "c": ("3", "LG")})
    assert [s.name for s in displays.connected()] == ["Dell (1)", "Dell (2)", "LG"]
