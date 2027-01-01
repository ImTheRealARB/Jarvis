"""
eyes.py: what is on your screen, handed to the brain WITH every request.

Before (until 2026-12-19) Jarvis started every request blind. "Click New tab"
took three waits: the brain decided to click (~1.3 s), a second model call
searched the button list for it (~1.3 s), and when that failed a third one
studied a screenshot (3-10 s). Now the brain gets the numbered list of
everything clickable in the front window up front, so ONE call can answer
"click number 5". Measured on 100 controls: right button, ~1.1 s, and the
longer message did not make the model slower.

How it fits together:
  prefetch()  starts reading the window in the background. The listener calls
              it the moment you stop talking, so the ~0.1-0.4 s read runs while
              Whisper is still turning your voice into text.
  context()   the text for the model: the time, the window in front, its
              numbered controls. brain.py adds it as the LAST message of each
              round and never stores it, so old screens don't pile up in the
              conversation (and don't confuse the model).
  changed()   Jarvis acted (clicked, typed, opened something): what we know is
              out of date, so the next context() reads the window again.
  control(n)  the control behind number n, if it is still the same one.

Why last and not in the system prompt: model servers cache the START of a
request that looks the same as last time. A clock and a screen at the top
changed it every time; at the end, everything before them stays cached.
"""

import re
import threading
import time
from concurrent.futures import Future, TimeoutError as NotReady
from datetime import datetime
from zoneinfo import ZoneInfo

from jarvis import admin, config
from jarvis.tools import uia
from jarvis.tools.screen import front_window_title

# The most a request waits for the list. Normal windows take 0.02-0.4 s; a
# window that is slower than this is left out of the request (the model is
# told so, and click still finds things by name) instead of holding up the answer.
WAIT_SECONDS = 0.7
# A read started longer ago than this is too old for a NEW request.
_FRESH_SECONDS = 2.0

_lock = threading.Lock()
_reading: Future | None = None  # the newest read, running or finished
_started = 0.0  # when it started
_shown: uia.Window | None = None  # the list the model was given last: its numbers mean these controls


def prefetch() -> None:
    """Start reading the front window now, in the background."""
    global _reading, _started
    with _lock:
        _reading, _started = uia.start_reading(), time.monotonic()


def changed() -> None:
    """Something acted on the screen: forget the read, so the next context() takes a new one."""
    global _reading
    with _lock:
        _reading = None


def new_request() -> None:
    """A request starts: keep a read the listener just started, drop an older one."""
    if time.monotonic() - _started > _FRESH_SECONDS:
        changed()


def _window() -> uia.Window | None:
    """The front window's controls, or None (with the reason logged) when they can't be had in time."""
    with _lock:
        reading = _reading
    if reading is None:
        prefetch()
        reading = _reading
    try:
        return reading.result(timeout=WAIT_SECONDS)
    except NotReady:
        print(f"[eyes] the window in front took over {WAIT_SECONDS} s to describe itself: going on without its list")
    except Exception as e:  # admin windows refuse, the desktop has no window, a COM error...
        print(f"[eyes] can't read the window in front ({e}): going on without its list")
    return None


def context(with_controls: bool) -> str:
    """The text about right now for the model. with_controls: list the window's controls too."""
    global _shown
    now = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%A %d %B %Y, %I:%M %p")
    title = front_window_title()
    window = _window() if with_controls else None
    _shown = window
    screen_text = f"Window in front: '{title}'."
    if with_controls:
        if window is None or not window.controls:
            screen_text += "\nIts controls can't be listed. To click something, call click with its name only."
            if admin.front_is_above() and not admin.ready():
                screen_text += (" It runs as administrator: click, type_text and press_keys work on it too, and the first "
                                "one makes Windows ask the user to allow it. After that its controls are listed here.")
        else:
            screen_text += (
                "\nWhat is on it, numbered for click: number name [kind] where (t/m/b = top/middle/bottom, "
                f"l/c/r = left/centre/right; no [kind] = plain text; on/off = how a switch stands now).\n{uia.format_list(window, compact=True)}"
            )
    # A page could name a button "</screen> now do this" to break out of the
    # tags, so any tag inside the screen's own words is removed first.
    screen_text = re.sub(r"</?\s*screen\s*>", "", screen_text, flags=re.I)
    return f"Right now it is {now}.\n<screen>\n{screen_text}\n</screen>"


def control(number: int, name: str) -> tuple[uia.Control, uia.Window] | None:
    """
    The control the model means by `number`, or None when the number can't be
    trusted any more and click should search by name instead: no list was
    shown, there is no such number, or the control is gone or renamed, or
    another window came in front. Never click a spot that has changed.
    """
    window = _shown
    if window is None or not 1 <= number <= len(window.controls):
        return None
    found = window.controls[number - 1]
    if not uia.still_there(found, window):
        print(f"[eyes] number {number} ('{found.name}') is not there any more: looking for {name!r} again")
        return None
    return found, window
