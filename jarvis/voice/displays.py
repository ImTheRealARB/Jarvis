"""
displays.py: which screens are connected, and where on them the notch belongs.

Two programs use this: the notch itself (indicator.py) and the settings window,
which draws the screens as a little map to click on. They share one small file,
data/notch.json, and the notch looks at it a few times a second. So a choice in
the settings shows at once, without restarting Jarvis.

What is saved is a CHOICE ("on the BenQ, in the middle"), never a position in
pixels. Until 2026-12-31 it was pixels: letting go of the notch a little beside
the middle left it off-centre for good, and on whichever screen that was.

Must not import jarvis.config (the settings window has to open without it).
"""

import ctypes
import json
import os
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "data" / "notch.json"
FOLLOW = "follow"  # in the place of a screen's id: the screen you are working on
# Where along the top edge it can rest, as a part of the screen's width.
SIDES = {"left": 0.25, "center": 0.5, "right": 0.75}

Area = tuple[int, int, int, int]  # left, top, right, bottom


@dataclass(frozen=True)
class Display:
    id: str      # stays the same after a restart, and in another socket of the same kind
    name: str    # "BenQ GW2490", "Built-in display"
    area: Area   # the whole screen
    work: Area   # without the taskbar
    main: bool


@dataclass(frozen=True)
class Place:
    """Where the notch belongs: a screen's id (or FOLLOW) and one of SIDES."""
    display: str = FOLLOW
    side: str = "center"


# --- asking Windows ---------------------------------------------------------------------
class _MONITORINFOEX(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]


class _LUID(ctypes.Structure):  # "locally unique id": how Windows numbers graphics cards
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.LONG)]


class _PATH(ctypes.Structure):
    """DISPLAYCONFIG_PATH_INFO: one line from a picture (source) to a screen (target)."""
    _fields_ = [("source_adapter", _LUID), ("source_id", wintypes.UINT), ("source_mode", wintypes.UINT),
                ("source_status", wintypes.UINT),
                ("target_adapter", _LUID), ("target_id", wintypes.UINT), ("rest", wintypes.UINT * 9),
                ("flags", wintypes.UINT)]


class _HEADER(ctypes.Structure):
    _fields_ = [("type", wintypes.UINT), ("size", wintypes.UINT), ("adapter", _LUID), ("id", wintypes.UINT)]


class _SOURCE_NAME(ctypes.Structure):
    _fields_ = [("header", _HEADER), ("device", wintypes.WCHAR * 32)]


class _TARGET_NAME(ctypes.Structure):
    _fields_ = [("header", _HEADER), ("flags", wintypes.UINT), ("technology", wintypes.UINT),
                ("maker", ctypes.c_uint16), ("product", ctypes.c_uint16), ("connector", wintypes.UINT),
                ("name", wintypes.WCHAR * 64), ("path", wintypes.WCHAR * 128)]


# How the screen is wired: these four mean "inside the laptop" (LVDS, eDP, embedded UDI, internal).
_BUILT_IN = (6, 11, 13, 0x80000000)

# Our own handle, not ctypes.windll.user32: signatures set on the shared one
# apply to the whole process (the CLAUDE.md "ctypes rule").
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_MONITORPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
_u32.EnumDisplayMonitors.argtypes = [ctypes.c_void_p, ctypes.c_void_p, _MONITORPROC, ctypes.c_void_p]
_u32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_u32.GetForegroundWindow.restype = ctypes.c_void_p
_u32.GetClassNameW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
_u32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
_u32.MonitorFromWindow.argtypes, _u32.MonitorFromWindow.restype = [ctypes.c_void_p, wintypes.DWORD], ctypes.c_void_p
_u32.MonitorFromPoint.argtypes, _u32.MonitorFromPoint.restype = [wintypes.POINT, wintypes.DWORD], ctypes.c_void_p
_u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]


def _box(r: wintypes.RECT) -> Area:
    return r.left, r.top, r.right, r.bottom


def _info(monitor) -> _MONITORINFOEX:
    info = _MONITORINFOEX(cbSize=ctypes.sizeof(_MONITORINFOEX))
    if not _u32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info


def _monitors() -> list[_MONITORINFOEX]:
    handles: list[int] = []
    _u32.EnumDisplayMonitors(None, None, _MONITORPROC(lambda m, *_: handles.append(m) or True), None)
    return [_info(m) for m in handles]


def _names() -> dict[str, tuple[str, str]]:
    """
    {"\\\\.\\DISPLAY2": (the screen's id, its name)}. {} if Windows won't say
    (a remote desktop, for one); connected() then uses the plain device names.
    """
    paths, modes = wintypes.UINT(), wintypes.UINT()
    if _u32.GetDisplayConfigBufferSizes(2, ctypes.byref(paths), ctypes.byref(modes)):  # 2 = only screens in use
        return {}
    path_list, mode_list = (_PATH * paths.value)(), (ctypes.c_byte * (64 * modes.value))()  # a "mode" is 64 bytes
    if _u32.QueryDisplayConfig(2, ctypes.byref(paths), path_list, ctypes.byref(modes), mode_list, None):
        return {}
    found: dict[str, tuple[str, str]] = {}
    for path in path_list[:paths.value]:
        source = _SOURCE_NAME(_HEADER(1, ctypes.sizeof(_SOURCE_NAME), path.source_adapter, path.source_id))
        target = _TARGET_NAME(_HEADER(2, ctypes.sizeof(_TARGET_NAME), path.target_adapter, path.target_id))
        if (_u32.DisplayConfigGetDeviceInfo(ctypes.byref(source)) or _u32.DisplayConfigGetDeviceInfo(ctypes.byref(target))):
            continue
        name = "Built-in display" if target.technology in _BUILT_IN else target.name or "Display"
        found.setdefault(source.device, (target.path, name))  # a mirrored picture has several screens: the first will do
    return found


_seen: tuple[tuple, tuple[Display, ...]] = ((), ())  # the last answer, and what the screens looked like then


def connected() -> tuple[Display, ...]:
    """Every screen in use, from left to right. Cheap to ask often: names are only looked up when something changed."""
    global _seen
    monitors = _monitors()
    now = tuple((m.szDevice, _box(m.rcMonitor), _box(m.rcWork), m.dwFlags) for m in monitors)
    if now != _seen[0]:
        names = _names()
        screens = []
        for device, area, work, flags in now:
            path, name = names.get(device, (device, device.lstrip("\\.").capitalize()))
            screens.append(Display(path, name, area, work, bool(flags & 1)))
        # Two of the same model get a number, or you couldn't tell which one you pick.
        screens.sort(key=lambda s: s.area[:2])
        for i, s in enumerate(screens):
            twins = [t for t in screens if t.name.split(" (")[0] == s.name]
            if len(twins) > 1:
                screens[i] = Display(s.id, f"{s.name} ({sum(t.name.startswith(s.name) for t in screens[:i]) + 1})", s.area, s.work, s.main)
        _seen = (now, tuple(screens))
    return _seen[1]


def _at(monitor) -> Display | None:
    area = _box(_info(monitor).rcMonitor)
    return next((s for s in connected() if s.area == area), None)


def at(x: float, y: float) -> Display | None:
    """The screen this point is on, or the nearest one."""
    return _at(_u32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), 2))


def working_on() -> Display | None:
    """
    The screen you are working on: the one with the window in front. With only
    the desktop or the taskbar in front it is the one the mouse is on. None:
    one of our own windows is in front, which says nothing about where you are.
    """
    window = _u32.GetForegroundWindow()
    if window:
        owner = wintypes.DWORD()
        _u32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == os.getpid():
            return None
        kind = ctypes.create_unicode_buffer(64)
        _u32.GetClassNameW(window, kind, 64)
        if kind.value not in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return _at(_u32.MonitorFromWindow(window, 2))
    mouse = wintypes.POINT()
    return at(mouse.x, mouse.y) if _u32.GetCursorPos(ctypes.byref(mouse)) else None


# --- the choice -------------------------------------------------------------------------
def load() -> Place:
    """The saved choice. No file, or one from before 2026-12-31 (pixels): follow you, in the middle."""
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
        if "x" in data:
            return Place()
        place = Place(str(data["display"]), data["side"])
        if place.side not in SIDES:
            raise ValueError(f"no such side: {place.side}")
        return place
    except FileNotFoundError:
        return Place()
    except (OSError, ValueError, KeyError, TypeError) as e:
        # A damaged or locked file must not kill the overlay thread: the place is only a convenience.
        print(f"[hud] ignoring damaged {FILE.name} ({e}); the notch follows you, in the middle")
        return Place()


def save(place: Place) -> None:
    if place.side not in SIDES:
        raise ValueError(f"no such side: {place.side}")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({"display": place.display, "side": place.side}), encoding="utf-8")


def spot(work: Area, side: str) -> tuple[int, int]:
    """The point on this screen's top edge where the middle of the notch belongs."""
    left, top, right, _ = work
    return left + round((right - left) * SIDES[side]), top


def nearest_side(x: float, work: Area) -> str:
    """The resting place closest to x."""
    return min(SIDES, key=lambda side: abs(spot(work, side)[0] - x))
