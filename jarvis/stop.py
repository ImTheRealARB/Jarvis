"""
stop.py: the emergency brake. "Stop" halts whatever Jarvis is doing;
"Quit" closes Jarvis completely.

Why this exists: on 2026-12-08 Jarvis spent 85 s retrying a spreadsheet
with no way to interrupt it, and it runs with no window (pythonw), so
there was nothing to close either. The tray icon (tray.py) and a click
on the on-screen badge (indicator.py) both call into this module.

How "stop" reaches everything:
  - `requested()` is a flag (a threading.Event) that the brain checks while
    the model is writing and while a tool runs, so it gives up within ~0.1 s.
  - Modules that run things in the background (the voice, autoscroll,
    browser scripts) hand us their own stop function with `on_stop(fn)`.
    This module imports none of them, so there are no circular imports:
    they import us, never the other way round.
"""

import os
import threading

import psutil

_flag = threading.Event()
_reason = ""  # why the last stop happened, for the HUD ("" = you pressed stop)
_handlers: list = []  # functions to call on stop, registered by other modules
_handlers_lock = threading.Lock()  # protects _handlers if modules register/stop across threads
# Programs Jarvis opens for you to use, which quitting must leave open.
KEEP_OPEN = {"gridcraft.exe", "brave.exe", "chrome.exe", "msedge.exe"}


def on_stop(fn) -> None:
    """Register a function to run when the user presses stop."""
    with _handlers_lock:
        _handlers.append(fn)


def requested() -> bool:
    """True after stop was pressed, until the next request starts."""
    return _flag.is_set()


def clear() -> None:
    """Called when a new request starts: the old stop no longer applies."""
    global _reason
    _reason = ""
    _flag.clear()


def reason() -> str:
    """Why the last stop happened ("" when you pressed stop yourself)."""
    return _reason


def stop_everything(why: str = "") -> None:
    """
    Halt the current answer, the voice, autoscroll and browser scripts.
    Background Claude Code jobs go on (see tools/claude_code.py).
    why: said on the HUD and in the log when it wasn't a plain stop press,
    e.g. "you took over (mouse moved)" from takeover.py.
    """
    global _reason
    _reason = why
    print(f"[jarvis] stop: {why}" if why else "[jarvis] stop pressed")
    _flag.set()
    with _handlers_lock:
        handlers = list(_handlers)
    for fn in handlers:
        try:
            fn()
        except Exception as e:  # one broken handler must not block the others
            print(f"[jarvis] stop handler {fn.__name__} failed: {e}")


def quit_jarvis() -> None:
    """Stop everything, close every program Jarvis started, then exit."""
    stop_everything()
    print("[jarvis] quitting")
    # Helper processes (Claude Code, OpenCode Browse, gridcraft-cli) would
    # otherwise outlive us. Each is killed with its own children (Claude
    # Code runs through cmd.exe, so the real claude.exe is a grandchild).
    # Windows you are using are spared: GridCraft opened by
    # build_spreadsheet is our child too, and may hold your unsaved edits.
    for child in psutil.Process().children():
        try:
            if child.name().lower() in KEEP_OPEN:
                continue
            for process in child.children(recursive=True) + [child]:
                process.kill()
        except psutil.Error:  # already gone
            pass
    # os._exit ends the process at once. A normal sys.exit() would wait for
    # threads stuck in a network call or the microphone loop: the very hang
    # this button exists to escape.
    os._exit(0)
