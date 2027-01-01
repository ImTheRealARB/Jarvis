"""admin.py: the helper for programs that run as administrator. It is started for real here, but without the rights, so Windows asks nothing."""

import pytest

from jarvis import admin, hands
from jarvis.tools import clicking, desktop, uia


@pytest.fixture
def helper():
    admin.ensure("open")
    yield
    admin.close()


def test_the_helper_answers_and_reports_errors(helper):
    assert admin.ready() and admin.ask("hello") == {"elevated": False}
    with pytest.raises(RuntimeError, match="not a window call"):
        admin.ask("window", hwnd=1, call="DestroyWindow", numbers=[])
    assert admin.ready()  # an error in one order doesn't end it


def test_the_helper_runs_scripts_by_the_same_rules(helper):
    job = admin.ask("run", script="Remove-Item x", allow="look", folder="C:/")
    while not (answer := admin.ask("output", job=job))["done"]:
        pass
    assert '"change"' in answer["text"]


def test_a_helper_that_went_away_is_noticed(helper):
    admin._line.close()
    with pytest.raises(RuntimeError, match="went away"):
        admin.ask("hello")
    assert not admin.ready()


def test_clicks_and_keys_for_an_administrators_window_go_through_the_helper(monkeypatch):
    orders = []
    monkeypatch.setattr(admin, "above_us", lambda hwnd: True)
    monkeypatch.setattr(admin, "ensure", lambda: None)
    monkeypatch.setattr(admin, "ask", lambda what, **inputs: orders.append((what, inputs)) or len(inputs.get("events", ())))
    monkeypatch.setattr(hands, "click", lambda x, y: pytest.fail("Windows would have thrown this click away"))
    clicking._mouse_click(5, 6)
    desktop._send(desktop._build_combo_events([0x11, 0x41]))
    assert orders[0] == ("mouse", {"x": 5, "y": 6})
    assert [e[0] for e in orders[1][1]["events"]] == [0x11, 0x41, 0x41, 0x11]


def test_a_no_to_windows_reaches_the_model_in_plain_words(monkeypatch):
    def no(arguments, verb):
        raise admin.NotAllowed("the answer was no")

    monkeypatch.setattr(admin, "above_us", lambda hwnd: True)
    monkeypatch.setattr(admin, "_launch", no)
    with pytest.raises(admin.NotAllowed):
        clicking.click("Scan")
    assert not admin.ready()


def test_a_switch_shows_how_it_stands():
    window = uia.Window("Startup apps", (0, 0, 900, 900), uia.trim(
        [("CCleaner", 50000, (0, 0, 50, 20), None, "off"), ("Discord", 50000, (0, 30, 50, 50), None, "on"),
         ("Back", 50000, (0, 60, 50, 80), None, "")], (0, 0, 900, 900)))
    assert uia.format_list(window, compact=True).splitlines() == ["1 CCleaner [button, off] tl", "2 Discord [button, on] tl", "3 Back [button] tl"]
