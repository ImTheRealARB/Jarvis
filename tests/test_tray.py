"""Tray icon: the status line and keeping the Windows menu in step with Jarvis's state."""

from jarvis import tray
from jarvis.voice import indicator


class _FakeIcon:
    """Stands in for pystray.Icon: records icon swaps and menu rebuilds, stops after a few loops."""

    def __init__(self, loops: int) -> None:
        self._loops = loops
        self.icon = None
        self.menu_rebuilds = 0

    @property
    def visible(self) -> bool:
        self._loops -= 1
        return self._loops >= 0

    def update_menu(self) -> None:
        self.menu_rebuilds += 1


def test_status_line_follows_the_state(monkeypatch):
    monkeypatch.setattr(tray, "_get_paused", None)
    monkeypatch.setattr(indicator, "get_state", lambda: "thinking")
    assert tray.status_line() == "Jarvis is thinking"


def test_status_line_says_paused_over_any_state(monkeypatch):
    monkeypatch.setattr(tray, "_get_paused", lambda: True)
    monkeypatch.setattr(indicator, "get_state", lambda: "speaking")
    assert "paused" in tray.status_line()


def test_menu_is_rebuilt_when_the_state_changes(monkeypatch):
    # Regression: pystray builds the Windows menu once; without update_menu() the
    # "Talk"/"Stop" label and the status line stayed at their startup values.
    states = iter(["idle", "idle", "listening"])
    monkeypatch.setattr(tray, "_get_paused", None)
    monkeypatch.setattr(indicator, "get_state", lambda: next(states))
    monkeypatch.setattr(tray.time, "sleep", lambda _s: None)
    icon = _FakeIcon(loops=3)
    tray._watch_state(icon)
    assert icon.menu_rebuilds == 2  # once for the first state, once for idle -> listening
    assert icon.icon is tray._STATE_ICONS["listening"]

