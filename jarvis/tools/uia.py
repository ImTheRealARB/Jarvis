"""
uia.py: reads the controls of the window in front (buttons, tabs, links,
text boxes...) through Windows UI Automation, and turns them into a short
numbered list a text model can choose from.

Why a list instead of a screenshot: every Windows app describes its own
controls to screen readers through UI Automation ("UIA"): the name, the
kind ("button") and the exact box on screen. Reading that takes about
0.1 s and costs no image-model call, and the box is exact, so the pointer
lands in the middle of the real button instead of near it.

How it is read, in one round trip:
  FindAllBuildCache asks the app for every on-screen element under the
  window AND, in the same call, for each element's name, kind and box (the
  "cache request"). Asking element by element would be one slow
  cross-process call per property per element.

Its own thread: UIA is a COM API (Windows' component system). COM needs
each thread to declare how it will be used (CoInitializeEx) and the
brain's tool threads are already set up differently by other tools. One
long-lived worker thread, set up once for UIA (multi-threaded, as
Microsoft recommends for UIA clients, and per-monitor DPI aware so every
box is in real screen pixels), runs every query.

Chromium apps (Brave, Chrome, Electron apps such as Claude) only describe
their web content once a screen reader has asked: the first query returns
just the window frame. warm_up(), called when you press the talk key,
makes that first ask, so by the time Jarvis points the page is readable.

Idea credit: giving the model a numbered list of the front window's
controls instead of a screenshot comes from Nus Companion by Pranav Desu
(Apache-2.0, https://github.com/potlakai/nus-companion). The code here is
written for Jarvis.
"""

import ctypes
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# The list sent to the model is capped so the prompt stays small and fast.
MAX_CONTROLS = 150
MAX_NAME = 60  # characters of each control's name

# UIA's numbers for each kind of control (fixed by Windows: UIA_ButtonControlTypeId
# is 50000 and so on), mapped to the word the model sees. Tier 1 = things you
# click or type in; tier 2 = things you read. Kinds missing here (panes, title
# bars, separators, scroll bars, toolbars...) are layout, never a target.
KINDS: dict[int, tuple[str, int]] = {
    50000: ("button", 1),
    50002: ("check box", 1),
    50003: ("drop-down", 1),
    50004: ("text box", 1),
    50005: ("link", 1),
    50007: ("list item", 1),
    50011: ("menu item", 1),
    50013: ("radio button", 1),
    50015: ("slider", 1),
    50016: ("spinner", 1),
    50019: ("tab", 1),
    50024: ("tree item", 1),
    50029: ("cell", 1),
    50031: ("split button", 1),
    50035: ("column header", 1),
    50006: ("image", 2),
    50008: ("list", 2),
    50012: ("progress bar", 2),
    50017: ("status bar", 2),
    50020: ("text", 2),
    50026: ("group", 2),
    50028: ("table", 2),
    50030: ("document", 2),
    50036: ("table", 2),
}


@dataclass(frozen=True)
class Control:
    name: str
    kind: str
    box: tuple[int, int, int, int]  # left, top, right, bottom in real screen pixels
    tier: int = 1

    @property
    def centre(self) -> tuple[int, int]:
        left, top, right, bottom = self.box
        return (left + right) // 2, (top + bottom) // 2


@dataclass(frozen=True)
class Window:
    title: str
    box: tuple[int, int, int, int]
    controls: list[Control]


def clean_name(name: str) -> str:
    """One line, no runs of spaces, at most MAX_NAME characters."""
    name = re.sub(r"\s+", " ", name or "").strip()
    return name if len(name) <= MAX_NAME else name[: MAX_NAME - 3].rstrip() + "..."


def _clip(box, window_box) -> tuple[int, int, int, int] | None:
    """The part of `box` inside the window, or None if no part is."""
    left, top = max(box[0], window_box[0]), max(box[1], window_box[1])
    right, bottom = min(box[2], window_box[2]), min(box[3], window_box[3])
    if right - left < 2 or bottom - top < 2:
        return None
    return left, top, right, bottom


def trim(raw: list[tuple[str, int, tuple[int, int, int, int]]], window_box, limit: int = MAX_CONTROLS) -> list[Control]:
    """
    From UIA's raw (name, kind number, box) triples to the list the model
    sees: named, a kind worth pointing at, visible inside the window, no
    duplicates, clickable things first when there are too many, then in
    reading order (top to bottom, left to right).
    """
    seen, kept = set(), []
    for name, kind_id, box in raw:
        name = clean_name(name)
        if not name or kind_id not in KINDS:
            continue
        box = _clip(box, window_box)
        if box is None:
            continue
        kind, tier = KINDS[kind_id]
        key = (name.lower(), kind, box)
        if key in seen:
            continue
        seen.add(key)
        kept.append(Control(name, kind, box, tier))
    # Over the cap: keep tier 1 before tier 2; sorted() is stable, so UIA's own
    # order (roughly reading order) decides within a tier.
    kept = sorted(kept, key=lambda c: c.tier)[:limit]
    return sorted(kept, key=lambda c: (c.box[1], c.box[0]))


def where(point: tuple[int, int], window_box) -> str:
    """'top left', 'middle', 'bottom right'... of a point, by thirds of the window."""
    left, top, right, bottom = window_box
    x, y = point
    col = min(2, max(0, int(3 * (x - left) / max(1, right - left))))
    row = min(2, max(0, int(3 * (y - top) / max(1, bottom - top))))
    rows, cols = ("top", "middle", "bottom"), ("left", "centre", "right")
    if row == 1 and col == 1:
        return "middle"
    if row == 1:
        return f"middle {cols[col]}"
    return f"{rows[row]} {cols[col]}" if col != 1 else rows[row]


def format_list(window: Window) -> str:
    """The numbered list the model reads: '12. Save [button] top left'."""
    return "\n".join(
        f"{i}. {c.name} [{c.kind}] {where(c.centre, window.box)}" for i, c in enumerate(window.controls, 1)
    )


# --- the UIA thread --------------------------------------------------------
# Everything below runs only on _worker's single thread (see the docstring).
_uia = None  # the comtypes UIAutomationClient module, loaded on that thread
_automation = None  # the IUIAutomation object, made on that thread


def _start_thread() -> None:
    global _uia, _automation
    import comtypes
    import comtypes.client

    comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    # Real (physical) pixels for every box, the same units as screenshots and
    # the pointer window: -4 is DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2.
    _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    comtypes.client.GetModule("UIAutomationCore.dll")  # builds the Python wrapper once
    from comtypes.gen import UIAutomationClient as uia

    _uia = uia
    _automation = comtypes.client.CreateObject(uia.CUIAutomation8, interface=uia.IUIAutomation2)
    # A hung app would otherwise block a query for up to a minute; 2 s each
    # and the query fails loudly instead.
    _automation.ConnectionTimeout = 2000
    _automation.TransactionTimeout = 2000


_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uia", initializer=_start_thread)

# Our own handle to user32, so these signatures can't clash with other
# modules' (argtypes on the shared ctypes.windll.user32 are process-wide).
_user32 = ctypes.WinDLL("user32")
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.GetForegroundWindow.restype = ctypes.c_void_p
_user32.IsIconic.argtypes = [ctypes.c_void_p]
_user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]


def _read_front_window() -> Window:
    """Runs on the UIA thread. The front window's title, box and trimmed controls."""
    uia = _uia
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        raise RuntimeError("no window is in front")
    if _user32.IsIconic(hwnd):
        raise RuntimeError("the window in front is minimised")
    buffer = ctypes.create_unicode_buffer(512)
    _user32.GetWindowTextW(hwnd, buffer, 512)

    root = _automation.ElementFromHandle(ctypes.c_void_p(hwnd))
    r = root.CurrentBoundingRectangle
    window_box = (r.left, r.top, r.right, r.bottom)

    cache = _automation.CreateCacheRequest()
    for prop in (uia.UIA_NamePropertyId, uia.UIA_ControlTypePropertyId, uia.UIA_BoundingRectanglePropertyId):
        cache.AddProperty(prop)
    on_screen = _automation.CreatePropertyCondition(uia.UIA_IsOffscreenPropertyId, False)
    found = root.FindAllBuildCache(uia.TreeScope_Descendants, on_screen, cache)
    raw = []
    for i in range(found.Length):
        element = found.GetElement(i)
        b = element.CachedBoundingRectangle
        raw.append((element.CachedName or "", element.CachedControlType, (b.left, b.top, b.right, b.bottom)))
    return Window(buffer.value, window_box, trim(raw, window_box))


def read_front_window() -> Window:
    """The front window's controls (about 0.1 s). Raises if UIA can't read it."""
    return _worker.submit(_read_front_window).result(timeout=10)


def warm_up() -> None:
    """Ask the front window for its controls now, in the background (see the docstring)."""

    def done(future) -> None:
        if future.exception() is not None:
            print(f"[uia] warm-up read failed: {future.exception()}")

    _worker.submit(_read_front_window).add_done_callback(done)
