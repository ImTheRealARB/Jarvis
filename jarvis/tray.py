"""
tray.py: Jarvis's icon in the Windows system tray (the icons next to the clock).

Jarvis runs with no window, so this icon is your quick control panel:
  - left-click        = Talk when Jarvis is idle, Stop when it is busy
  - right-click menu  = a status line (what Jarvis is doing right now), then
                        Talk or Stop / Pause or Resume Listening / Settings /
                        Open Log / Open Sheets Folder / Quit Jarvis
The icon also changes colour with Jarvis's live state, using the Amber hand
palette (voice/style.py): amber idle and speaking, white listening (your
turn), dim amber thinking, red error, grey stopped, and a hollow grey ring
while paused.
"""

import os
from pathlib import Path
import threading
import time

import pystray
from PIL import Image, ImageDraw

from jarvis import config, stop
from jarvis.settings.launch import open_settings
from jarvis.voice import indicator, style

# Optional pause/resume hooks registered by main.py when voice mode is enabled.
_get_paused = None
_set_paused = None
# Talk/stop hook registered by main.py when voice mode is enabled.
_talk = None


def set_talk_action(fn) -> None:
    """Register what a left-click does when voice is on (listen, or stop if busy)."""
    global _talk
    _talk = fn


def set_pause_toggle(getter, setter) -> None:
    """Register listener pause state callbacks without creating circular imports."""
    global _get_paused, _set_paused
    _get_paused = getter
    _set_paused = setter


def _make_icon(rgb: tuple[int, int, int], core: bool = True) -> Image.Image:
    """Draw a crisp 64x64 ring (+ core dot unless core=False) in the given RGB colour."""
    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, size - 6, size - 6), outline=(*rgb, 255), width=8)
    if core:
        draw.ellipse((23, 23, size - 23, size - 23), fill=(*rgb, 255))
    return image


_STATE_ICONS = {
    "idle": _make_icon(style.AMBER),
    "listening": _make_icon(style.YOU),       # white: it is your turn to talk
    "thinking": _make_icon(style.AMBER_DIM),
    "speaking": _make_icon(style.AMBER),
    "stopped": _make_icon(style.GREY),
    "error": _make_icon(style.RED),
    "paused": _make_icon(style.GREY, core=False),  # hollow, so it differs from a brief "stopped"
}

# The first, greyed-out line of the right-click menu: what Jarvis is doing now,
# so you can check on it without opening anything.
_STATUS_LINES = {
    "idle": 'Jarvis is waiting for "Hey Jarvis"' if config.WAKE_WORD else "Jarvis is ready",
    "listening": "Jarvis is listening",
    "thinking": "Jarvis is thinking",
    "speaking": "Jarvis is speaking",
    "stopped": "Jarvis stopped",
    "error": "Jarvis hit an error (see Open Log)",
}


def status_line() -> str:
    """The menu's status line for the current state (paused wins over everything)."""
    if _get_paused and _get_paused():
        return "Jarvis is paused (not listening)"
    return _STATUS_LINES.get(indicator.get_state(), "Jarvis is ready")


def _toggle_pause() -> None:
    if _get_paused and _set_paused:
        _set_paused(not _get_paused())


def _open_log() -> None:
    log_path = config.DATA_DIR / "jarvis.log"
    if log_path.exists():
        os.startfile(str(log_path))


def _open_sheets() -> None:
    folder = Path.home() / "Documents" / "Jarvis Sheets"
    folder.mkdir(parents=True, exist_ok=True)
    os.startfile(str(folder))


def _watch_state(icon: pystray.Icon) -> None:
    """Update the tray icon colour when Jarvis's state or mic-pause changes."""
    last_key = None
    while icon.visible:
        paused = bool(_get_paused()) if _get_paused else False
        key = "paused" if paused else indicator.get_state()
        if key not in _STATE_ICONS:
            key = "idle"
        if key != last_key:
            icon.icon = _STATE_ICONS[key]
            # pystray builds the Windows menu once and only rebuilds it when told to,
            # so labels that depend on state (the status line, "Talk" vs "Stop")
            # would otherwise stay stuck at whatever they were at startup.
            icon.update_menu()
            last_key = key
        time.sleep(0.4)


def _run() -> None:
    def pause_label(_item) -> str:
        return "Resume Listening" if (_get_paused and _get_paused()) else "Pause Listening"

    def click_label(_item) -> str:
        return "Talk" if (_talk and indicator.get_state() == "idle") else "Stop"

    def click_action() -> None:
        if _talk:
            _talk()  # the listener decides: listen when idle, stop when busy
        else:
            stop.stop_everything()

    menu = pystray.Menu(
        # Greyed out (enabled=False): it is information, not something to click.
        pystray.MenuItem(lambda _item: status_line(), None, enabled=False),
        pystray.Menu.SEPARATOR,
        # default=True: runs on plain left-click of the tray icon.
        pystray.MenuItem(click_label, lambda: click_action(), default=True),
        pystray.MenuItem(
            pause_label,
            lambda: _toggle_pause(),
            visible=lambda _item: _set_paused is not None,
        ),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Settings...", lambda: open_settings()),
        pystray.MenuItem("Open Log", lambda: _open_log()),
        pystray.MenuItem("Open Sheets Folder", lambda: _open_sheets()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit Jarvis", lambda: stop.quit_jarvis()),
    )
    icon = pystray.Icon("jarvis", _STATE_ICONS["idle"], "Jarvis (click to talk or stop)", menu)
    threading.Thread(target=_watch_state, args=(icon,), daemon=True, name="tray-watch").start()
    icon.run()


def start() -> None:
    """Show the tray icon, in its own background thread."""
    threading.Thread(target=_run, daemon=True, name="tray").start()
