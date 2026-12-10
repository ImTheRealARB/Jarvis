"""
tray.py: Jarvis's icon in the Windows system tray (the icons next to the clock).

Jarvis runs with no window, so this icon is your quick control panel:
  - left-click        = Talk when Jarvis is idle, Stop when it is busy
  - right-click menu  = Stop / Pause or Resume Listening / Settings / Open Log /
                        Open Sheets Folder / Quit Jarvis
The icon ring also changes colour to reflect Jarvis's live state (cyan idle/
listening, violet thinking, gold speaking, crimson stopped, gray paused).
"""

import os
from pathlib import Path
import threading
import time

import pystray
from PIL import Image, ImageDraw

from jarvis import config, stop
from jarvis.settings.launch import open_settings
from jarvis.voice import indicator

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


def _make_icon(rgb: tuple[int, int, int]) -> Image.Image:
    """Draw a crisp 64x64 ring + core dot in the given RGB colour."""
    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((6, 6, size - 6, size - 6), outline=(*rgb, 255), width=8)
    draw.ellipse((23, 23, size - 23, size - 23), fill=(*rgb, 255))
    return image


_STATE_ICONS = {
    "idle": _make_icon((65, 185, 235)),
    "listening": _make_icon((40, 225, 255)),
    "thinking": _make_icon((145, 110, 255)),
    "speaking": _make_icon((255, 168, 45)),
    "stopped": _make_icon((235, 65, 80)),
    "error": _make_icon((240, 90, 50)),
    "paused": _make_icon((130, 140, 155)),
}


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
