"""
windows.py: moving, sizing and switching windows ("snap this left",
"put Brave on the left and VS Code on the right", "minimise everything").

Two halves:
  * GEOMETRY: pure functions. Given a screen's work area (the screen minus the
    taskbar) and a place name, work out the rectangle. No Windows calls, so
    tests can feed them made-up screens.
  * WINDOWS: the ctypes calls that read and move real windows.

A rectangle is always (left, top, right, bottom) in physical screen pixels.

Every success message starts with fixed words ("Moved ", "Maximised ", ...)
because instant.py recognises success by them. A failure never starts with one.
"""

import ctypes
import os
import time
from contextlib import contextmanager
from ctypes import wintypes

from jarvis import admin, config, stop
from jarvis.tools import desktop, uia  # its window search and focusing are reused, not copied
from jarvis.instant import DRY_RUN_PREFIX
from jarvis.tools.schema import tool

Rect = tuple[int, int, int, int]

# Our own handles with our own signatures (CLAUDE.md "ctypes rule"): setting a
# signature on ctypes.windll.user32 changes it for every other module too.
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_dwm = ctypes.WinDLL("dwmapi", use_last_error=True)


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


class _WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT), ("showCmd", wintypes.UINT),
                ("ptMinPosition", wintypes.POINT), ("ptMaxPosition", wintypes.POINT),
                ("rcNormalPosition", wintypes.RECT)]


_HWND = ctypes.c_void_p
_MONITORPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)


def _sig(dll, name: str, restype, *argtypes) -> None:
    """Declare one function's signature, so 64-bit handles are never cut short."""
    function = getattr(dll, name)
    function.restype, function.argtypes = restype, list(argtypes)


_sig(_user32, "GetForegroundWindow", _HWND)
_sig(_user32, "IsWindow", wintypes.BOOL, _HWND)
_sig(_user32, "IsWindowVisible", wintypes.BOOL, _HWND)
_sig(_user32, "PostMessageW", wintypes.BOOL, _HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(_user32, "IsIconic", wintypes.BOOL, _HWND)
_sig(_user32, "IsZoomed", wintypes.BOOL, _HWND)
_sig(_user32, "IsHungAppWindow", wintypes.BOOL, _HWND)
_sig(_user32, "ShowWindow", wintypes.BOOL, _HWND, ctypes.c_int)
_sig(_user32, "GetWindowRect", wintypes.BOOL, _HWND, ctypes.POINTER(wintypes.RECT))
_sig(_user32, "SetWindowPos", wintypes.BOOL, _HWND, _HWND, ctypes.c_int, ctypes.c_int,
     ctypes.c_int, ctypes.c_int, wintypes.UINT)
_sig(_user32, "GetWindowPlacement", wintypes.BOOL, _HWND, ctypes.POINTER(_WINDOWPLACEMENT))
_sig(_user32, "SetWindowPlacement", wintypes.BOOL, _HWND, ctypes.POINTER(_WINDOWPLACEMENT))
_sig(_user32, "GetClassNameW", ctypes.c_int, _HWND, wintypes.LPWSTR, ctypes.c_int)
_sig(_user32, "GetWindowTextW", ctypes.c_int, _HWND, wintypes.LPWSTR, ctypes.c_int)
_sig(_user32, "GetWindowTextLengthW", ctypes.c_int, _HWND)
_sig(_user32, "GetWindowLongW", ctypes.c_long, _HWND, ctypes.c_int)
_sig(_user32, "GetWindowThreadProcessId", wintypes.DWORD, _HWND, ctypes.POINTER(wintypes.DWORD))
_sig(_user32, "MonitorFromWindow", ctypes.c_void_p, _HWND, wintypes.DWORD)
_sig(_user32, "GetMonitorInfoW", wintypes.BOOL, ctypes.c_void_p, ctypes.POINTER(_MONITORINFO))
_sig(_user32, "EnumDisplayMonitors", wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p,
     _MONITORPROC, wintypes.LPARAM)
_sig(_user32, "SetThreadDpiAwarenessContext", ctypes.c_void_p, ctypes.c_void_p)
_sig(_dwm, "DwmGetWindowAttribute", ctypes.c_long, _HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
_sig(_dwm, "DwmFlush", ctypes.c_long)

_SW_MAXIMIZE, _SW_MINIMIZE, _SW_SHOWMINNOACTIVE, _SW_RESTORE = 3, 6, 7, 9
_SWP_NOZORDER, _SWP_NOACTIVATE = 0x0004, 0x0010
_GWL_STYLE, _GWL_EXSTYLE = -16, -20
_WS_THICKFRAME, _WS_EX_TOOLWINDOW = 0x00040000, 0x00000080
_DWMWA_EXTENDED_FRAME_BOUNDS, _DWMWA_CLOAKED = 9, 14
_MONITOR_DEFAULTTONEAREST = 2
_ACCESS_DENIED = 5
# The taskbar, the taskbar on a second screen, and the two windows that are the desktop.
_SHELL_CLASSES = frozenset({"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW"})


# --- geometry (pure: no Windows calls) --------------------------------------------

# Each place as fractions of the work area: (left, top, right, bottom).
_PLACES = {
    "left": (0, 0, 1 / 2, 1), "right": (1 / 2, 0, 1, 1),
    "top": (0, 0, 1, 1 / 2), "bottom": (0, 1 / 2, 1, 1),
    "top_left": (0, 0, 1 / 2, 1 / 2), "top_right": (1 / 2, 0, 1, 1 / 2),
    "bottom_left": (0, 1 / 2, 1 / 2, 1), "bottom_right": (1 / 2, 1 / 2, 1, 1),
    "left_third": (0, 0, 1 / 3, 1), "middle_third": (1 / 3, 0, 2 / 3, 1), "right_third": (2 / 3, 0, 1, 1),
    "left_two_thirds": (0, 0, 2 / 3, 1), "right_two_thirds": (1 / 3, 0, 1, 1),
}
WHERE = (*_PLACES, "centre", "maximise", "minimise", "restore", "next_screen", "main_screen", "full_height")


def target_rect(work: Rect, where: str, current: Rect) -> Rect:
    """
    Where the VISIBLE window should end up. `current` is where it is now, which
    only "centre" and "full_height" need (they keep some of its size).

    Edges, not widths, are rounded: the left half's right edge and the right
    half's left edge are the same number, so the two can't overlap or gap.
    """
    left, top, right, bottom = work
    width, height = right - left, bottom - top
    if where in _PLACES:
        fl, ft, fr, fb = _PLACES[where]
        return (left + round(width * fl), top + round(height * ft),
                left + round(width * fr), top + round(height * fb))
    w = min(current[2] - current[0], width)
    h = min(current[3] - current[1], height)
    if where == "centre":
        x, y = left + (width - w) // 2, top + (height - h) // 2
        return (x, y, x + w, y + h)
    if where == "full_height":
        x = min(max(current[0], left), right - w)  # same column, but kept on the screen
        return (x, top, x + w, bottom)
    raise ValueError(f"'{where}' isn't a place a window can go.")


def add_border(target: Rect, window: Rect, frame: Rect) -> Rect:
    """
    Windows 10 and 11 give every window an invisible resize border, so the
    rectangle Windows moves (`window`) is bigger than the one you see (`frame`).
    Grow the target by that difference, so what you SEE lands on the target.
    """
    return tuple(target[i] + (window[i] - frame[i]) for i in range(4))


def next_screen_rect(current: Rect, old: Rect, new: Rect) -> Rect:
    """The same relative place and size on another screen's work area."""
    old_w, old_h = old[2] - old[0], old[3] - old[1]
    new_w, new_h = new[2] - new[0], new[3] - new[1]
    w = min(round((current[2] - current[0]) * new_w / old_w), new_w)
    h = min(round((current[3] - current[1]) * new_h / old_h), new_h)
    x = new[0] + round((current[0] - old[0]) * new_w / old_w)
    y = new[1] + round((current[1] - old[1]) * new_h / old_h)
    x = min(max(x, new[0]), new[2] - w)  # never hanging off the edge
    y = min(max(y, new[1]), new[3] - h)
    return (x, y, x + w, y + h)


# --- reading real windows ---------------------------------------------------------

class _Refused(Exception):
    """A window would not do as asked. The message is a sentence for the user."""


@contextmanager
def _real_pixels():
    """
    Per-monitor DPI awareness for this thread, then put back. Without it,
    Windows hands a scaled-down, pretend coordinate system to programs on a
    125% or 150% screen, which would not match what DwmGetWindowAttribute says.
    """
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # -4 = per-monitor aware v2
    try:
        yield
    finally:
        if previous:
            _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def _tuple(r: wintypes.RECT) -> Rect:
    return (r.left, r.top, r.right, r.bottom)


def _window_rect(hwnd: int) -> Rect:
    r = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(r)):
        raise _Refused("That window closed before I could move it.")
    return _tuple(r)


def _frame_rect(hwnd: int) -> Rect:
    """The part of the window you can see."""
    r = wintypes.RECT()
    if _dwm.DwmGetWindowAttribute(hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)):
        return _window_rect(hwnd)  # a window with no frame has no invisible border either
    return _tuple(r)


def _usable(hwnd: int | None) -> bool:
    """Is this an ordinary window of another program, one Jarvis may move?"""
    if not hwnd or not _user32.IsWindowVisible(hwnd) or not _user32.GetWindowTextLengthW(hwnd):
        return False
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if pid.value == os.getpid():  # Jarvis's own dial and overlays
        return False
    name = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(hwnd, name, 256)
    if name.value in _SHELL_CLASSES:
        return False
    if _user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) & _WS_EX_TOOLWINDOW:  # floating helpers, not real windows
        return False
    cloaked = wintypes.DWORD()  # hidden by Windows itself: another virtual desktop, a sleeping Store app
    _dwm.DwmGetWindowAttribute(hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
    return not cloaked.value


# Spoken names that differ from the program's file name. Program names, not
# title words: "word" must not switch to a web page that mentions a word.
_PROGRAMS = {
    "vs code": {"code.exe"}, "vscode": {"code.exe"}, "visual studio code": {"code.exe"},
    "edge": {"msedge.exe"}, "microsoft edge": {"msedge.exe"}, "google chrome": {"chrome.exe"},
    "file explorer": {"explorer.exe"}, "explorer": {"explorer.exe"}, "files": {"explorer.exe"},
    "word": {"winword.exe"}, "excel": {"excel.exe"}, "powerpoint": {"powerpnt.exe"},
    "terminal": {"windowsterminal.exe"}, "outlook": {"outlook.exe", "olk.exe"},
}


def _window_for(app: str) -> int | None:
    """The handle of an OPEN window of this app, or None. Never starts anything."""
    name = app.strip().lower().removeprefix("the ").removesuffix(" window").removesuffix(" app")
    if not name:
        return None
    # desktop._find_window takes "windows that were here before a launch" and
    # prefers any match NOT among them. Passing the windows we must not touch
    # makes it skip those, without a second copy of its search.
    skip = {h for h in desktop._visible_windows() if not _usable(h)}
    # First by program ("brave" is brave.exe even when a tab says something else),
    # then by a whole word in the title.
    hwnd = desktop._find_window("", program=_PROGRAMS.get(name, {f"{name}.exe"}), prefer_new=skip)
    if not _usable(hwnd) and name not in _PROGRAMS:
        hwnd = desktop._find_window(name, prefer_new=skip)
    return hwnd if _usable(hwnd) else None


_NICE_NAMES = {"msedge": "Edge", "code": "VS Code", "explorer": "File Explorer", "winword": "Word",
               "powerpnt": "PowerPoint", "windowsterminal": "Terminal", "olk": "Outlook"}


def _name(hwnd: int) -> str:
    """What to call this window out loud: its program, not its long title."""
    stem = desktop._program_name(hwnd).removesuffix(".exe")
    if stem in ("", "applicationframehost"):  # Store apps all share one host, so use the title
        buffer = ctypes.create_unicode_buffer(200)
        _user32.GetWindowTextW(hwnd, buffer, 200)
        return buffer.value or "that window"
    return _NICE_NAMES.get(stem, stem[:1].upper() + stem[1:])


def _monitors() -> list[Rect]:
    """Every screen's work area, left to right."""
    found: list[Rect] = []

    def look(monitor, _dc, _rect, _data):
        found.append(_work_area_of(monitor))
        return True

    _user32.EnumDisplayMonitors(None, None, _MONITORPROC(look), 0)
    return sorted(found)


def _work_area_of(monitor: int) -> Rect:
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not _user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise _Refused("Windows wouldn't tell me the size of that screen.")
    return _tuple(info.rcWork)


def _work_area(hwnd: int) -> Rect:
    """The work area of the screen this window is (mostly) on."""
    return _work_area_of(_user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST))


# --- changing real windows --------------------------------------------------------

_ADMIN = "{} won't let me move it. It is probably running as administrator, and Jarvis isn't."


def _tell(hwnd: int, call: str, *numbers: int) -> bool:
    """One Windows call on a window, through the helper if its program runs as administrator (admin.py)."""
    if admin.above_us(hwnd):
        admin.ensure()
        return admin.ask("window", hwnd=hwnd, call=call, numbers=list(numbers))
    return getattr(_user32, call)(hwnd, *numbers)


def _ready(hwnd: int) -> None:
    # ShowWindow waits for the program to answer, so a frozen one would freeze Jarvis too.
    if _user32.IsHungAppWindow(hwnd):
        raise _Refused(f"{_name(hwnd)} isn't responding, so I left it alone.")


def _unmaximise(hwnd: int) -> None:
    """Back to a normal, movable window, whether it was minimised or maximised."""
    for _ in range(2):  # a minimised window that was maximised needs two goes
        if not (_user32.IsIconic(hwnd) or _user32.IsZoomed(hwnd)):
            return
        _tell(hwnd, "ShowWindow", _SW_RESTORE)
    if _user32.IsIconic(hwnd) or _user32.IsZoomed(hwnd):
        raise _Refused(_ADMIN.format(_name(hwnd)))


def _set_pos(hwnd: int, r: Rect) -> None:
    ok = _tell(hwnd, "SetWindowPos", 0, r[0], r[1], r[2] - r[0], r[3] - r[1], _SWP_NOZORDER | _SWP_NOACTIVATE)
    if not ok:
        if ctypes.get_last_error() == _ACCESS_DENIED:
            raise _Refused(_ADMIN.format(_name(hwnd)))
        raise _Refused(f"Windows wouldn't move {_name(hwnd)} (error {ctypes.get_last_error()}).")


def _move(hwnd: int, target: Rect) -> None:
    """Put the visible part of the window on `target`."""
    _dwm.DwmFlush()  # after a restore, wait one screen refresh so the frame size is current
    # Two passes: moving to a screen with different scaling changes the border's
    # width, which the second pass measures and corrects.
    for _ in range(2):
        frame = _frame_rect(hwnd)
        if frame == target:
            return
        _set_pos(hwnd, add_border(target, _window_rect(hwnd), frame))


def _maximise(hwnd: int) -> None:
    _tell(hwnd, "ShowWindow", _SW_MAXIMIZE)
    if not _user32.IsZoomed(hwnd):
        raise _Refused(f"{_name(hwnd)} wouldn't maximise. It may be fixed in size or running as administrator.")


# --- remembering, so it can be put back -------------------------------------------

_undo: list[tuple[int, _WINDOWPLACEMENT, Rect]] = []  # the window(s) of the last move
_minimised: list[int] = []  # what show_desktop put away, front window first


def _snapshot(hwnd: int) -> tuple[int, _WINDOWPLACEMENT, Rect]:
    placement = _WINDOWPLACEMENT(length=ctypes.sizeof(_WINDOWPLACEMENT))
    if not _user32.GetWindowPlacement(hwnd, ctypes.byref(placement)):
        raise _Refused("That window closed before I could move it.")
    # The rectangle too: for a window snapped with Win+arrows, the placement
    # holds the size from BEFORE the snap, not what is on screen.
    return hwnd, placement, _window_rect(hwnd)


def _is_main(work: Rect) -> bool:
    """Windows puts the main screen's top-left corner at (0, 0); a taskbar there moves the work area in a little."""
    return 0 <= work[0] < 200 and 0 <= work[1] < 200


def _place(hwnd: int, where: str) -> str:
    """Do one arrangement to one window. Returns the success sentence."""
    _ready(hwnd)
    name = _name(hwnd)
    if where == "maximise":
        _maximise(hwnd)
        return f"Maximised {name}."
    if where == "minimise":
        _tell(hwnd, "ShowWindow", _SW_MINIMIZE)
        if not _user32.IsIconic(hwnd):
            raise _Refused(_ADMIN.format(name))
        return f"Minimised {name}."
    if where == "restore":
        was = bool(_user32.IsIconic(hwnd) or _user32.IsZoomed(hwnd))
        _tell(hwnd, "ShowWindow", _SW_RESTORE)
        if was and not _user32.IsIconic(hwnd) or not was:
            return f"Restored {name}."
        raise _Refused(_ADMIN.format(name))

    resizable = _user32.GetWindowLongW(hwnd, _GWL_STYLE) & _WS_THICKFRAME
    if where in ("next_screen", "main_screen"):
        screens = _monitors()
        if where == "main_screen" and _is_main(_work_area(hwnd)):
            return f"Moved {name} nowhere: it is already on the main screen."
        if len(screens) < 2:
            raise _Refused("There's only one screen, so there is nowhere else to move it.")
        was_max = bool(_user32.IsZoomed(hwnd))
        _unmaximise(hwnd)
        old = _work_area(hwnd)
        new = (next(s for s in screens if _is_main(s)) if where == "main_screen"
               else screens[(screens.index(old) + 1) % len(screens)])
        _move(hwnd, next_screen_rect(_frame_rect(hwnd), old, new))
        if was_max:
            _maximise(hwnd)
        return f"Moved {name} to the {'main' if where == 'main_screen' else 'other'} screen."

    if not resizable and where != "centre":
        raise _Refused(f"{name} has a fixed size, so it can't be snapped.")
    _unmaximise(hwnd)
    work = _work_area(hwnd)
    target = target_rect(work, where, _frame_rect(hwnd))
    _move(hwnd, target)

    said = {"centre": "to the centre", "full_height": "to full height"}.get(
        where, "to the " + where.replace("_", " ") + (" half" if where in ("left", "right", "top", "bottom") else ""))
    # Some apps refuse to go below a certain size. Keep them on the screen and say so.
    got = _frame_rect(hwnd)
    w, h = got[2] - got[0], got[3] - got[1]
    if w > target[2] - target[0] + 2 or h > target[3] - target[1] + 2:
        x = max(work[0], min(target[0], work[2] - w))
        y = max(work[1], min(target[1], work[3] - h))
        _move(hwnd, (x, y, x + w, y + h))
        return f"Moved {name} {said}, though it won't shrink all the way to that size."
    return f"Moved {name} {said}."


# --- the tools --------------------------------------------------------------------

# Words a model might pass as "app" that simply mean the window in front.
_FRONT_WORDS = {"", "this", "it", "this window", "current window", "window", "the window", "active window"}


def arrange_window(where: str = "", app: str = "", second_app: str = "") -> str:
    """Move or resize one window, or put two next to each other."""
    where = (where or "").strip().lower().replace(" ", "_").replace("-", "_")
    where = {"center": "centre", "maximize": "maximise", "minimize": "minimise"}.get(where, where)
    if second_app:
        return side_by_side(second_app, app) if where == "right" else side_by_side(app, second_app)
    if where not in WHERE:
        return f"I don't know the place '{where}'. Choose one of: {', '.join(WHERE)}."
    with _real_pixels():
        named = app.strip().lower() not in _FRONT_WORDS
        hwnd = _window_for(app) if named else _user32.GetForegroundWindow()
        if named and not hwnd:
            return f"{app} isn't open."
        if not _usable(hwnd):
            return "There's no window in front that I can move."
        try:
            before = _snapshot(hwnd)
            said = _place(hwnd, where)
        except _Refused as refusal:
            return str(refusal)
        _undo[:] = [before]
        if named and where != "minimise":
            desktop._bring_to_front(hwnd)  # you named it, so you want to see it
        return said


def side_by_side(left_app: str, right_app: str) -> str:
    """Two open windows, each taking half of the screen the left one is on."""
    with _real_pixels():
        windows = []
        for app in (left_app, right_app):
            hwnd = _user32.GetForegroundWindow() if app.strip().lower() in _FRONT_WORDS else _window_for(app)
            if not _usable(hwnd):
                return f"{app or 'That window'} isn't open."
            windows.append(hwnd)
        left, right = windows
        if left == right:
            return f"{left_app} and {right_app} are the same window, so they can't go side by side."
        try:
            for hwnd in windows:
                _ready(hwnd)
                if not _user32.GetWindowLongW(hwnd, _GWL_STYLE) & _WS_THICKFRAME:
                    raise _Refused(f"{_name(hwnd)} has a fixed size, so it can't be snapped.")
            _undo[:] = [_snapshot(left), _snapshot(right)]  # saved first, so a half-done pair can be undone
            _unmaximise(left)
            work = _work_area(left)  # one screen for both, or they would not be side by side
            for hwnd, where in ((left, "left"), (right, "right")):
                _unmaximise(hwnd)
                _move(hwnd, target_rect(work, where, _frame_rect(hwnd)))
        except _Refused as refusal:
            return str(refusal)
        desktop._bring_to_front(right)
        desktop._bring_to_front(left)  # last, so the keyboard goes to the left one
        return f"Moved {_name(left)} to the left and {_name(right)} to the right."


def switch_to(app: str) -> str:
    """Bring an already open window to the front. Does not open anything."""
    with _real_pixels():
        hwnd = _window_for(app)
        if not hwnd:
            return f"{app} isn't open."
        desktop._bring_to_front(hwnd)
        if _user32.GetForegroundWindow() != hwnd:
            return f"Windows wouldn't let me bring {_name(hwnd)} to the front."
        return f"Switched to {_name(hwnd)}."


_WM_CLOSE = 0x0010


def close_window(app: str = "") -> str:
    """Ask one window to close, like pressing its X: a program with unsaved work asks about it itself."""
    named = app.strip().lower() not in _FRONT_WORDS
    hwnd = _window_for(app) if named else _user32.GetForegroundWindow()
    if named and not hwnd:
        return f"{app} isn't open."
    if not _usable(hwnd):
        return "There's no window in front that I can close."
    name = _name(hwnd)
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would close {name}. Nothing was closed."
    if not _tell(hwnd, "PostMessageW", _WM_CLOSE, 0, 0):
        return _ADMIN.format(name)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not stop.requested():
        if not _user32.IsWindow(hwnd) or not _user32.IsWindowVisible(hwnd):
            return f"Closed {name}."
        time.sleep(0.03)
    desktop._bring_to_front(hwnd)  # so the question it is asking can be seen
    return f"{name} is still open. It is probably asking whether to save: tell the user, don't answer it for them."


# What people call a page of Windows Settings -> its address (Microsoft's "ms-settings:" links).
SETTINGS = {"home": "", "wifi": "network-wifi", "bluetooth": "bluetooth", "network": "network-status", "vpn": "network-vpn",
            "hotspot": "network-mobilehotspot", "display": "display", "night light": "nightlight", "sound": "sound",
            "dark mode": "colors", "wallpaper": "personalization-background", "notifications": "notifications",
            "battery": "batterysaver", "storage": "storagesense", "apps": "appsfeatures", "default apps": "defaultapps",
            "startup apps": "startupapps", "updates": "windowsupdate", "mouse": "mousetouchpad", "touchpad": "devices-touchpad",
            "keyboard": "typing", "language": "regionlanguage", "date and time": "dateandtime", "printers": "printers",
            "microphone privacy": "privacy-microphone", "camera privacy": "privacy-webcam", "about": "about"}


_SETTINGS_FRAME = 12  # controls the Settings window has before its page is in it


def open_windows_settings(page: str) -> str:
    """Open one page of Windows Settings directly, instead of clicking there."""
    address = SETTINGS.get(page.strip().lower())
    if address is None:
        return f"I don't know the settings page '{page}'. Choose one of: {', '.join(SETTINGS)}."
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would open the {page} settings. Nothing was opened."
    os.startfile(f"ms-settings:{address}")
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and not stop.requested():
        # The window belongs to Windows' shared host for Store apps, so it is known by its title.
        hwnd = desktop._find_window("settings", program="applicationframehost.exe")
        if _usable(hwnd):  # Windows keeps a hidden, sleeping Settings window around
            desktop._bring_to_front(hwnd)
            # Its switches load after the window does. Without this wait the model
            # got a list of 3 controls and nothing to click (2026-12-30).
            if _user32.GetForegroundWindow() == hwnd and len(uia.read_front_window().controls) > _SETTINGS_FRAME:
                return f"Opened the {page} settings."
        time.sleep(0.05)
    return f"Asked Windows for the {page} settings, but the page didn't show up in time. Check the window."


def _all_windows() -> list[int]:
    """Every window Jarvis may touch, front one first (the order Windows lists them)."""
    handles = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, _HWND, ctypes.c_void_p)
    def collect(hwnd, _):
        if _usable(hwnd):
            handles.append(int(hwnd))
        return True

    desktop._user32.EnumWindows(collect, 0)
    return handles


def show_desktop() -> str:
    """Minimise every window, remembering which ones so they can come back."""
    with _real_pixels():
        done, stuck = [], 0
        for hwnd in _all_windows():
            if _user32.IsIconic(hwnd):
                continue  # already down: not ours to bring back later
            if not _user32.IsHungAppWindow(hwnd):
                _user32.ShowWindow(hwnd, _SW_SHOWMINNOACTIVE)
            if _user32.IsIconic(hwnd):
                done.append(hwnd)
            else:
                stuck += 1
        # Saying it twice must not forget the first batch.
        _minimised[:] = done + [h for h in _minimised if h not in done and _user32.IsIconic(h)]
        if stuck and not done:
            return "Nothing could be minimised. Those windows are probably running as administrator."
        note = f" {stuck} wouldn't minimise." if stuck else ""
        return f"Showing the desktop.{note}"


def restore_windows() -> str:
    """Bring back exactly the windows show_desktop minimised."""
    with _real_pixels():
        count = 0
        for hwnd in reversed(_minimised):  # back to front, so they stack as they were
            # Skip ones you have since closed or already brought back yourself.
            if _user32.IsWindow(hwnd) and _user32.IsIconic(hwnd) and not _user32.IsHungAppWindow(hwnd):
                _user32.ShowWindow(hwnd, _SW_RESTORE)
                count += not _user32.IsIconic(hwnd)
        front = _minimised[0] if _minimised else None
        _minimised.clear()
        if not count:
            return "There are no windows I minimised to bring back."
        if _user32.IsWindow(front):
            desktop._bring_to_front(front)
        return f"Brought back {count} window{'s' if count != 1 else ''}."


def undo_arrange() -> str:
    """Put the last moved window (or pair) back where it was."""
    with _real_pixels():
        names = []
        try:
            for hwnd, placement, rect in _undo:
                if not _user32.IsWindow(hwnd):
                    continue
                _ready(hwnd)
                if not _user32.SetWindowPlacement(hwnd, ctypes.byref(placement)):
                    raise _Refused(_ADMIN.format(_name(hwnd)))
                if not (_user32.IsIconic(hwnd) or _user32.IsZoomed(hwnd)):
                    _set_pos(hwnd, rect)
                names.append(_name(hwnd))
        except _Refused as refusal:
            return str(refusal)
        _undo.clear()
        if not names:
            return "I haven't moved a window that I could put back."
        return f"Moved {' and '.join(names)} back."


# Only what the model needs is shown to it: every tool makes every request longer.
TOOLS = [
    (
        tool(
            "arrange_window",
            "Snap, move, maximise or minimise an open window.",
            {
                "where": {"type": "string", "enum": list(WHERE)},
                "app": {"type": "string", "description": "Empty = the window in front"},
                "second_app": {"type": "string", "description": "Side by side: app left, second_app right"},
            },
            ["where"],
        ),
        arrange_window,
    ),
    (
        tool("switch_to", "Bring an already open app's window to the front.", {"app": {"type": "string"}}, ["app"]),
        switch_to,
    ),
    (
        tool("close_window", "Close an open app's window (it asks about unsaved work itself). One browser tab: browser_tabs.",
             {"app": {"type": "string", "description": "Empty = the window in front"}}),
        close_window,
    ),
    (
        tool("open_windows_settings", "Open a page of Windows Settings directly. To change something there, wait for the "
             "next message: it lists the page's switches, then click with `want`.",
             {"page": {"type": "string", "enum": list(SETTINGS)}}, ["page"]),
        open_windows_settings,
    ),
]

# --- the app a request names ("@Spotify create a playlist", see tags.py) -----------------
# Stricter than _window_for: a browser tab that merely has the app's name in
# its title is not the app. "Spotify - Web Player" in Brave must not be taken
# for Spotify when you asked for Spotify itself.
_BROWSERS = frozenset({"brave.exe", "chrome.exe", "msedge.exe", "firefox.exe", "opera.exe", "vivaldi.exe"})


def _programs_of(name: str) -> set[str]:
    """The program files this Start-menu app can be running as."""
    low = name.strip().lower()
    files = _PROGRAMS.get(low, set()) | {f"{low}.exe", f"{low.replace(' ', '')}.exe"}
    path = desktop.app_id(low).lower()  # for ordinary programs Windows' id ends in the file itself
    return files | ({path.rsplit("\\", 1)[-1]} if path.endswith(".exe") else set())


def _is_app(program: str, title: str, name: str, programs: set[str]) -> bool:
    """Does a window with this program file and title belong to the app?"""
    title, low = title.strip().lower(), name.strip().lower()
    # Store apps share one host program and web apps run as the browser: their title is all there is.
    return program in programs or title == low or (program not in _BROWSERS and title.endswith(f" - {low}"))


def _described() -> list[tuple[int, str, str]]:
    """(handle, program file, title) of every open window, front one first."""
    found, buffer = [], ctypes.create_unicode_buffer(300)
    for hwnd in _all_windows():
        _user32.GetWindowTextW(hwnd, buffer, 300)
        found.append((hwnd, desktop._program_name(hwnd), buffer.value))
    return found


def _app_window(name: str) -> int | None:
    programs = _programs_of(name)
    return next((h for h, program, title in _described() if _is_app(program, title, name, programs)), None)


def is_open(name: str) -> bool:
    """Does this app have a window open?"""
    return _app_window(name) is not None


def open_apps() -> list[str]:
    """The Start-menu names of the apps that have a window open, front one first (what "@" offers)."""
    windows, names = _described(), []
    apps = desktop.app_names()
    by_program = {}
    for name in apps.values():
        for program in _programs_of(name):
            by_program.setdefault(program, name)
    for _, program, title in windows:
        name = apps.get(title.strip().lower()) or by_program.get(program)
        if name and name not in names:
            names.append(name)
    return names


def use_app(app: str) -> str:
    """Bring an app to the front: the window it has, or a new one when it isn't open."""
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would go to {app}. Nothing was opened."
    with _real_pixels():
        hwnd = _app_window(app)
        if hwnd:
            desktop._bring_to_front(hwnd)
            if _user32.GetForegroundWindow() == hwnd:
                return f"Switched to {app}."
            return f"Windows wouldn't let me bring {app} to the front."
    return desktop.open_app(app)


# Reached without the model (window_phrases.py, and brain.py for an app you
# name), so the model is not told about them.
EXTRA = {"show_desktop": show_desktop, "restore_windows": restore_windows, "undo_arrange": undo_arrange, "use_app": use_app}
