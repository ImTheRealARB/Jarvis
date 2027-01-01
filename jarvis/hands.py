"""
hands.py: the two lowest-level actions, a mouse click and key presses, as plain
Windows calls. In their own file because two programs use them: Jarvis, and the
administrator helper (admin_helper.py), which must not load the rest of Jarvis.
"""

import ctypes
import time
from ctypes import wintypes

_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copy: see CLAUDE.md, "ctypes rule"


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_LEFTDOWN, _LEFTUP = 0x0002, 0x0004


def click(x: int, y: int) -> None:
    """Left-click real screen pixel (x, y), then put the mouse back where it was."""
    # Per-monitor DPI aware for this call only, so (x, y) means real pixels here too.
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        home = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(home))
        if not _user32.SetCursorPos(x, y):
            error = ctypes.get_last_error()
            # Error 0 ("completed successfully") helps nobody: on 2027-01-01 the
            # model read it three times and gave up without knowing why.
            raise ctypes.WinError(error) if error else RuntimeError("Windows wouldn't let the mouse move there.")
        events = (_INPUT * 2)(_INPUT(type=0, mi=_MOUSEINPUT(0, 0, 0, _LEFTDOWN, 0, 0)),
                              _INPUT(type=0, mi=_MOUSEINPUT(0, 0, 0, _LEFTUP, 0, 0)))  # type 0 = mouse
        sent = _user32.SendInput(2, events, ctypes.sizeof(_INPUT))
        time.sleep(0.05)  # let the app see the click before the pointer leaves
        _user32.SetCursorPos(home.x, home.y)
        if sent != 2:
            raise RuntimeError(f"Windows accepted only {sent} of 2 mouse events")
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def keys(events: list[list[int]]) -> int:
    """Send key events, each [virtual key, scan code or character, flags]. Returns how many Windows took."""
    array = (_INPUT * len(events))(*(_INPUT(type=1, ki=_KEYBDINPUT(vk, scan, flags, 0, 0)) for vk, scan, flags in events))
    return _user32.SendInput(len(events), array, ctypes.sizeof(_INPUT))
