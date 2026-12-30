"""
Window management: the fixed phrases and the geometry. Nothing here moves a
real window: the screens and rectangles are made up.
"""

import pytest

from jarvis import window_phrases
from jarvis.tools import windows


def arrange(where, **more):
    return "arrange_window", {"where": where, **more}


@pytest.mark.parametrize("text, expected", [
    ("snap left", arrange("left")),
    ("snap right", arrange("right")),
    ("snap this to the left", arrange("left")),
    ("snap this left", arrange("left")),
    ("snap it to the right", arrange("right")),
    ("snap this window to the right side", arrange("right")),
    ("move this window to the right half", arrange("right")),
    ("move this to the left side of the screen", arrange("left")),
    ("put it on the left", arrange("left")),
    ("left half", arrange("left")),
    ("right half", arrange("right")),
    ("top half", arrange("top")),
    ("top right corner", arrange("top_right")),
    ("bottom left", arrange("bottom_left")),
    ("snap this to the top left corner", arrange("top_left")),
    ("move it to the bottom right", arrange("bottom_right")),
    ("left third", arrange("left_third")),
    ("snap this to the middle third", arrange("middle_third")),
    ("right third", arrange("right_third")),
    ("left two thirds", arrange("left_two_thirds")),
    ("snap right two thirds", arrange("right_two_thirds")),
    ("maximise", arrange("maximise")),
    ("maximize", arrange("maximise")),
    ("maximise this window", arrange("maximise")),
    ("maximize it", arrange("maximise")),
    ("maximize spotify", arrange("maximise", app="spotify")),
    ("minimise", arrange("minimise")),
    ("minimize this", arrange("minimise")),
    ("minimise the window", arrange("minimise")),
    ("minimise brave", arrange("minimise", app="brave")),
    ("restore this window", arrange("restore")),
    ("minimise everything", ("show_desktop", {})),
    ("minimize all windows", ("show_desktop", {})),
    ("show desktop", ("show_desktop", {})),
    ("show me the desktop", ("show_desktop", {})),
    ("hide all windows", ("show_desktop", {})),
    ("bring them back", ("restore_windows", {})),
    ("bring my windows back", ("restore_windows", {})),
    ("bring back the windows", ("restore_windows", {})),
    ("center this window", arrange("centre")),
    ("centre it", arrange("centre")),
    ("move this to the middle of the screen", arrange("centre")),
    ("make this full height", arrange("full_height")),
    ("move this to the other screen", arrange("next_screen")),
    ("move it to the other monitor", arrange("next_screen")),
    ("send this window to the next display", arrange("next_screen")),
    ("put it back", ("undo_arrange", {})),
    ("undo that move", ("undo_arrange", {})),
    ("put brave on the left", arrange("left", app="brave")),
    ("snap vs code to the right", arrange("right", app="vs code")),
    ("move spotify to the top right corner", arrange("top_right", app="spotify")),
    ("put brave on the left and spotify on the right", arrange("left", app="brave", second_app="spotify")),
    ("put brave on the left and vs code on the right", arrange("left", app="brave", second_app="vs code")),
    ("snap notepad right and brave left", arrange("right", app="notepad", second_app="brave")),
    ("brave and spotify side by side", arrange("left", app="brave", second_app="spotify")),
    ("put word and excel side by side", arrange("left", app="word", second_app="excel")),
    ("switch to spotify", ("switch_to", {"app": "spotify"})),
    ("switch to vs code", ("switch_to", {"app": "vs code"})),
    ("switch back to brave", ("switch_to", {"app": "brave"})),
    ("switch over to the notepad window", ("switch_to", {"app": "notepad"})),
    ("bring spotify to the front", ("switch_to", {"app": "spotify"})),
])
def test_phrases(text, expected):
    assert window_phrases.match(text) == expected


@pytest.mark.parametrize("text", [
    "close this window", "close everything", "close all windows", "close spotify", "quit brave",
    "switch to light mode", "switch to dark theme", "switch to hindi", "switch to the next tab",
    "switch to my other account", "switch to headphones", "switch to it", "switch off the wifi",
    "switch to brave and search for flights", "move to the next song", "put the milk on the list",
    "move left", "move right", "left", "right", "top", "make it bigger", "full screen this",
    "full screen", "minimise the volume", "maximise the brightness", "restore", "restore my backup",
    "move this to the top", "put this on the list", "move this file to the other folder",
    "put brave on the left and spotify on the left", "put a comment on the right", "undo",
    "go back", "show me the weather", "open spotify", "snap a photo", "",
])
def test_not_window_requests(text):
    assert window_phrases.match(text) is None


# A 2560x1440 screen with a 48 px taskbar, and a second screen to its right.
WORK = (0, 0, 2560, 1392)
SECOND = (2560, 0, 4480, 1032)
CURRENT = (100, 100, 900, 700)


def test_halves_touch_exactly_even_on_odd_widths():
    work = (0, 0, 1921, 1033)
    left = windows.target_rect(work, "left", CURRENT)
    right = windows.target_rect(work, "right", CURRENT)
    assert left[2] == right[0] and left[0] == 0 and right[2] == 1921


def test_thirds_fill_the_screen_without_gaps():
    a, b, c = (windows.target_rect(WORK, w, CURRENT) for w in ("left_third", "middle_third", "right_third"))
    assert (a[0], a[2], b[2], c[2]) == (0, b[0], c[0], 2560)
    assert windows.target_rect(WORK, "left_two_thirds", CURRENT)[2] == c[0]
    assert windows.target_rect(WORK, "right_two_thirds", CURRENT)[0] == a[2]


def test_quarters_centre_and_full_height():
    assert windows.target_rect(WORK, "bottom_right", CURRENT) == (1280, 696, 2560, 1392)
    assert windows.target_rect(WORK, "centre", CURRENT) == (880, 396, 1680, 996)
    assert windows.target_rect(WORK, "full_height", CURRENT) == (100, 0, 900, 1392)
    # A window bigger than the screen is centred at the screen's size.
    assert windows.target_rect(WORK, "centre", (0, 0, 9000, 9000)) == WORK


def test_screen_left_of_the_main_one_has_negative_coordinates():
    assert windows.target_rect((-1920, 0, 0, 1040), "right", CURRENT) == (-960, 0, 0, 1040)


def test_invisible_border_is_added_around_the_target():
    window, frame = (93, 100, 907, 707), (100, 100, 900, 700)  # 7 px left, right, bottom
    assert windows.add_border((0, 0, 1280, 1392), window, frame) == (-7, 0, 1287, 1399)


def test_next_screen_keeps_the_relative_place():
    assert windows.next_screen_rect((0, 0, 1280, 1392), WORK, SECOND) == (2560, 0, 3520, 1032)
    moved = windows.next_screen_rect((1280, 696, 2560, 1392), WORK, SECOND)
    assert moved == (3520, 516, 4480, 1032)


def test_next_screen_never_hangs_off_the_edge():
    moved = windows.next_screen_rect((2400, 1300, 3400, 2000), WORK, SECOND)
    assert moved[2] <= SECOND[2] and moved[3] <= SECOND[3]


def test_unknown_place_is_refused_in_words():
    assert "don't know the place" in windows.arrange_window("sideways")


def test_tools_are_few():
    assert [schema["function"]["name"] for schema, _ in windows.TOOLS] == ["arrange_window", "switch_to", "close_window",
                                                                         "open_windows_settings"]
    assert set(windows.EXTRA) == {"show_desktop", "restore_windows", "undo_arrange", "use_app"}


def test_app_that_is_not_open_moves_nothing(monkeypatch):
    monkeypatch.setattr(windows, "_window_for", lambda app: None)
    assert windows.switch_to("spotify") == "spotify isn't open."
    assert windows.arrange_window("left", app="spotify") == "spotify isn't open."
    assert windows.side_by_side("brave", "spotify") == "brave isn't open."


def test_nothing_to_bring_back_or_undo():
    windows._minimised.clear()
    windows._undo.clear()
    assert not windows.restore_windows().startswith("Brought back ")
    assert not windows.undo_arrange().startswith("Moved ")
