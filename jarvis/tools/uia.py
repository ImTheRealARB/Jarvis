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
  BuildUpdatedCache asks the app for the tree of on-screen elements under
  the window AND, in the same call, for each element's name, kind and box
  (the "cache request"). Asking element by element would be one slow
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
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from jarvis import admin, privacy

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
    # The live UIA element, for act(). Only ever touched on the UIA thread.
    element: object = field(default=None, compare=False, repr=False)
    state: str = ""  # "on", "off" or "partly on" for a switch or check box; "" for anything else

    @property
    def centre(self) -> tuple[int, int]:
        left, top, right, bottom = self.box
        return (left + right) // 2, (top + bottom) // 2


@dataclass(frozen=True)
class Far:
    """In place of a live element when the administrator helper read the window (admin.py): where it keeps the real one."""
    read: int
    place: int


@dataclass(frozen=True)
class Window:
    title: str
    box: tuple[int, int, int, int]
    controls: list[Control]
    hwnd: int = 0  # Windows' own number for this window (see still_there)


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


def trim(raw: list[tuple], window_box, limit: int = MAX_CONTROLS) -> list[Control]:
    """
    From UIA's raw (name, kind number, box[, element[, state]]) tuples to the list the model
    sees: named, a kind worth pointing at, visible inside the window, no
    duplicates, clickable things first when there are too many, then in
    reading order (top to bottom, left to right).
    """
    seen, kept = set(), []
    for name, kind_id, box, *more in raw:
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
        kept.append(Control(name, kind, box, tier, more[0] if more else None, more[1] if len(more) > 1 else ""))
    # Windows often reports the words on a button or link a second time, as a
    # "text" element inside it. Clicking either does the same thing, so the
    # inner one only costs tokens. Text elsewhere with the same name stays.
    buttons: dict[str, list] = {}
    for c in kept:
        if c.tier == 1:
            buttons.setdefault(c.name.casefold(), []).append(c.box)
    kept = [c for c in kept if c.tier == 1 or not any(
        left <= c.centre[0] <= right and top <= c.centre[1] <= bottom
        for left, top, right, bottom in buttons.get(c.name.casefold(), ()))]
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


_SHORT_PLACES = {
    "top left": "tl", "top": "t", "top right": "tr", "middle left": "ml", "middle": "m",
    "middle right": "mr", "bottom left": "bl", "bottom": "b", "bottom right": "br",
}


def format_list(window: Window, compact: bool = False) -> str:
    """
    The numbered list the model reads: '12. Save [button] top left'.
    compact=True ('12 Save [button] tl') is for the list sent with every round
    (eyes.py), where each character is paid for again and again. There, plain
    text carries no [kind] at all (the message says so).

    A switch says how it stands: '3 CCleaner [button, off] mr'. Without that the
    model had to guess, and spent a whole request switching off things that were
    off already (Startup apps, 2027-01-01).
    """
    def kind(c: Control) -> str:
        return f" [{c.kind}{', ' + c.state if c.state else ''}]"

    if compact:
        return "\n".join(
            f"{i} {c.name}{'' if c.kind == 'text' else kind(c)} {_SHORT_PLACES[where(c.centre, window.box)]}"
            for i, c in enumerate(window.controls, 1)
        )
    return "\n".join(
        f"{i}. {c.name}{kind(c)} {where(c.centre, window.box)}" for i, c in enumerate(window.controls, 1)
    )


# --- the UIA thread --------------------------------------------------------
# Everything below runs only on _worker's single thread (see the docstring).
_uia = None  # the comtypes UIAutomationClient module, loaded on that thread
_automation = None  # the IUIAutomation object, made on that thread


def _import_comtypes_elsewhere() -> None:
    """
    Make sure comtypes is imported, but NOT on this (the UIA) thread.

    `import comtypes` sets up COM, the Windows system UI Automation runs on,
    on the thread that imports it, in single-threaded mode (STA). This
    thread needs multi-threaded mode (MTA), and Windows refuses to switch a
    thread that is already set up ("Cannot change thread mode after it is
    set"). So if this thread were the first to import comtypes, the
    CoInitializeEx below would fail and UI Automation would stay broken
    until Jarvis restarted. Before 2026-12-17 that only worked because some
    other part of Jarvis happened to import comtypes first.

    A short-lived helper thread does the first import instead. Not a plain
    `import comtypes` at the top of this file: uia.py is imported at startup
    (through pointing.py), and comtypes takes ~65 ms to import.
    """
    import sys

    if "comtypes" in sys.modules:
        return
    import importlib

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="comtypes-import") as helper:
        helper.submit(importlib.import_module, "comtypes").result()  # .result() re-raises an import error


def _start_thread() -> None:
    global _uia, _automation
    _import_comtypes_elsewhere()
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


def _far_window() -> Window:
    """Runs on the UIA thread. The window in front, read by the administrator helper."""
    found = admin.ask("read")
    controls = [Control(name, kind, tuple(box), tier, Far(found["read"], place), state)
                for place, (name, kind, box, tier, state) in enumerate(found["controls"])]
    return Window(found["title"], tuple(found["box"]), controls, found["hwnd"])


def _read_front_window() -> Window:
    """Runs on the UIA thread. The front window's title, box and trimmed controls."""
    # An administrator's window tells us next to nothing about itself. The helper
    # reads it, if it is there already: only looking never makes Windows ask you.
    if admin.ready() and admin.front_is_above():
        return _far_window()
    uia = _uia
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        raise RuntimeError("no window is in front")
    if _user32.IsIconic(hwnd):
        raise RuntimeError("the window in front is minimised")
    buffer = ctypes.create_unicode_buffer(512)
    _user32.GetWindowTextW(hwnd, buffer, 512)

    root = _automation.ElementFromHandle(ctypes.c_void_p(hwnd))
    private = privacy.is_private(hwnd)  # a password manager: say it is there, list nothing on it
    r = root.CurrentBoundingRectangle
    window_box = (r.left, r.top, r.right, r.bottom)
    if private:
        return Window(buffer.value, window_box, [], hwnd)

    raw = _on_screen_elements(root, uia)
    return Window(buffer.value, window_box, trim(raw, window_box), hwnd)


_STATES = {0: "off", 1: "on", 2: "partly on"}  # UIA's numbers for how a switch or check box stands


def _on_screen_elements(root, uia) -> list[tuple]:
    """
    (name, kind, box, element, state) for every on-screen element under `root`, in
    the order they sit in the window's tree (a parent before its children).

    BuildUpdatedCache hands back the whole tree with every name, kind and box
    in it, in one call to the app. It replaced FindAllBuildCache, which took
    2-3 times as long on Brave and Electron windows and returned the same list
    (measured 2026-12-25 on five windows, 7 reads each). Walking the tree
    afterwards asks the app nothing: it is all here already.
    """
    cache = _automation.CreateCacheRequest()
    for prop in (uia.UIA_NamePropertyId, uia.UIA_ControlTypePropertyId, uia.UIA_BoundingRectanglePropertyId,
                 uia.UIA_IsTogglePatternAvailablePropertyId, uia.UIA_ToggleToggleStatePropertyId):
        cache.AddProperty(prop)
    # Keep the same elements as before: the ordinary "controls" view of the
    # window, without what is off screen. A skipped element's on-screen
    # children are still included.
    on_screen = _automation.CreatePropertyCondition(uia.UIA_IsOffscreenPropertyId, False)
    cache.TreeFilter = _automation.CreateAndCondition(_automation.ControlViewCondition, on_screen)
    cache.TreeScope = uia.TreeScope_Subtree
    top = root.BuildUpdatedCache(cache)

    raw: list[tuple] = []
    # A stack (last in, first out) instead of a function calling itself: a deep
    # web page can't run into Python's recursion limit.
    waiting = [top]
    while waiting:
        element = waiting.pop()
        if element is not top:  # the window itself is not one of its controls
            b = element.CachedBoundingRectangle
            state = ""
            if element.GetCachedPropertyValue(uia.UIA_IsTogglePatternAvailablePropertyId):
                state = _STATES.get(element.GetCachedPropertyValue(uia.UIA_ToggleToggleStatePropertyId), "")
            raw.append((element.CachedName or "", element.CachedControlType, (b.left, b.top, b.right, b.bottom), element, state))
        children = element.GetCachedChildren()
        if children:  # no children comes back as an empty (false) pointer
            # Pushed last-first, so the first child is popped first.
            waiting.extend(children.GetElement(i) for i in range(children.Length - 1, -1, -1))
    return raw


def read_front_window() -> Window:
    """The front window's controls (about 0.1 s). Raises if UIA can't read it."""
    return _worker.submit(_read_front_window).result(timeout=10)


def _window_text(hwnd: int, limit: int) -> str:
    """Runs on the UIA thread. The longest text any document or text area on screen in this window offers."""
    uia = _uia
    root = _automation.ElementFromHandle(ctypes.c_void_p(hwnd))
    offers_text = _automation.CreatePropertyCondition(uia.UIA_IsTextPatternAvailablePropertyId, True)
    on_screen = _automation.CreatePropertyCondition(uia.UIA_IsOffscreenPropertyId, False)
    # Pages, Word and Notepad are a "document" (50030); a terminal is plain "text" (50020).
    for kind in (50030, 50020):
        found = root.FindAll(uia.TreeScope_Subtree, _automation.CreateAndCondition(
            _automation.CreateAndCondition(offers_text, on_screen),
            _automation.CreatePropertyCondition(uia.UIA_ControlTypePropertyId, kind)))
        texts = [found.GetElement(i).GetCurrentPattern(uia.UIA_TextPatternId)
                 .QueryInterface(uia.IUIAutomationTextPattern).DocumentRange.GetText(limit) or ""
                 for i in range(min(found.Length, 5))]
        if best := max(texts, key=len, default="").strip():
            return best
    return ""


def window_text(hwnd: int, limit: int) -> str:
    """The text of the page or document in this window, also what isn't scrolled into view ("" = none)."""
    return _worker.submit(_window_text, hwnd, limit).result(timeout=10)


def _page_address(hwnd: int) -> str:
    """Runs on the UIA thread. Browsers give the page's address as the "value" of its document."""
    uia = _uia
    page = _automation.ElementFromHandle(ctypes.c_void_p(hwnd)).FindFirst(
        uia.TreeScope_Subtree, _automation.CreatePropertyCondition(uia.UIA_ControlTypePropertyId, 50030))
    value = page.GetCurrentPropertyValue(uia.UIA_ValueValuePropertyId) if page else ""
    return value if isinstance(value, str) and value.startswith("http") else ""


def page_address(hwnd: int) -> str:
    """The address of the page this browser window shows, "" if it isn't one."""
    return _worker.submit(_page_address, hwnd).result(timeout=10)


def _close_bar(hwnd: int, words: str) -> bool:
    """Runs on the UIA thread."""
    uia = _uia

    def named(kind: int, name: str, part: bool = False):
        by_name = (_automation.CreatePropertyConditionEx(uia.UIA_NamePropertyId, name,
                                                         uia.PropertyConditionFlags_IgnoreCase | uia.PropertyConditionFlags_MatchSubstring)
                   if part else _automation.CreatePropertyCondition(uia.UIA_NamePropertyId, name))
        return _automation.CreateAndCondition(_automation.CreatePropertyCondition(uia.UIA_ControlTypePropertyId, kind), by_name)

    window = _automation.ElementFromHandle(ctypes.c_void_p(hwnd))
    text = window.FindFirst(uia.TreeScope_Subtree, named(uia.UIA_TextControlTypeId, words, part=True))
    if not text:
        return False
    # The cross sits beside the words, so only look inside what holds them both:
    # never at a "Close" elsewhere in the window.
    bar = _automation.ControlViewWalker.GetParentElement(text)
    cross = bar.FindFirst(uia.TreeScope_Children, named(uia.UIA_ButtonControlTypeId, "Close")) if bar else None
    if not cross:
        return False
    cross.GetCurrentPattern(INVOKE).QueryInterface(uia.IUIAutomationInvokePattern).Invoke()
    return True


def close_bar(hwnd: int, words: str) -> bool:
    """Press the cross on the notice with these words in this window. False if there is none."""
    return _worker.submit(_close_bar, hwnd, words).result(timeout=10)


# Kinds that never take typing: button, link, list item, menu item, picture, tab.
# Not "group": some web editors are only that.
_NOT_FOR_TEXT = {50000, 50005, 50007, 50011, 50006, 50019}


def _takes_text() -> bool:
    """Runs on the UIA thread."""
    uia = _uia
    focused = _automation.GetFocusedElement()
    if focused.CurrentControlType in _NOT_FOR_TEXT:
        return False
    # A web page itself: a document that says it can't be edited. (Notepad and
    # Word are documents too, but they can.)
    return not (focused.CurrentControlType == 50030
                and focused.GetCurrentPropertyValue(uia.UIA_IsValuePatternAvailablePropertyId)
                and focused.GetCurrentPropertyValue(uia.UIA_ValueIsReadOnlyPropertyId))


def focus_takes_text() -> bool:
    """Would typing land in something? Only False when that is certain."""
    return _worker.submit(_takes_text).result(timeout=10)


@dataclass
class Tab:
    title: str
    showing: bool  # the one its window shows now
    hwnd: int
    element: object = field(repr=False, default=None)


# "Inbox - Memory usage - 212 MB": Brave and Chrome add this to a tab's name.
_TAB_EXTRAS = re.compile(r" - (?:Memory usage|High memory usage|Inactive tab|Audio (?:playing|muted)|Part of group)\b.*$")


def _tabs(hwnd: int) -> list[Tab]:
    """Runs on the UIA thread."""
    uia = _uia
    cache = _automation.CreateCacheRequest()
    for prop in (uia.UIA_NamePropertyId, uia.UIA_ClassNamePropertyId, uia.UIA_SelectionItemIsSelectedPropertyId):
        cache.AddProperty(prop)
    found = _automation.ElementFromHandle(ctypes.c_void_p(hwnd)).FindAllBuildCache(
        uia.TreeScope_Descendants, _automation.CreatePropertyCondition(uia.UIA_ControlTypePropertyId, 50019), cache)
    tabs = []
    for i in range(found.Length):
        element = found.GetElement(i)
        # Web pages have "tabs" of their own. The browser's are called Tab,
        # BraveTab or EdgeTab; a page's have its style names, or nothing.
        if re.fullmatch(r"[A-Za-z]*Tab", element.CachedClassName or ""):
            tabs.append(Tab(_TAB_EXTRAS.sub("", element.CachedName or ""),
                            bool(element.GetCachedPropertyValue(uia.UIA_SelectionItemIsSelectedPropertyId)), hwnd, element))
    return tabs


def tabs(hwnd: int) -> list[Tab]:
    """The tabs of this browser window (about 0.1 s)."""
    return _worker.submit(_tabs, hwnd).result(timeout=10)


def select_tab(tab: Tab) -> None:
    """Make its window show this tab."""
    _worker.submit(lambda: tab.element.GetCurrentPattern(SELECT).QueryInterface(
        _uia.IUIAutomationSelectionItemPattern).Select()).result(timeout=10)


def start_reading() -> Future:
    """Start reading the front window and return at once; .result() gives the Window (eyes.py)."""
    return _worker.submit(_read_front_window)


def _still_there(control: Control, window: Window) -> bool:
    """Runs on the UIA thread. Asks the app itself, through the live element."""
    from _ctypes import COMError

    if _user32.GetForegroundWindow() != window.hwnd:
        return False
    if isinstance(control.element, Far):
        return admin.ask("still_there", read=control.element.read, place=control.element.place)
    try:
        r = control.element.CurrentBoundingRectangle
        # Compared the way the list was made: shortened name, box clipped to the window.
        return (clean_name(control.element.CurrentName) == control.name
                and _clip((r.left, r.top, r.right, r.bottom), window.box) == control.box)
    except COMError:  # the app threw the control away (the page changed)
        return False


def still_there(control: Control, window: Window) -> bool:
    """Is this control still in the front window, with the same name, in the same place? (a few ms)"""
    return _worker.submit(_still_there, control, window).result(timeout=10)


def warm_up() -> None:
    """Ask the front window for its controls now, in the background (see the docstring)."""

    def done(future) -> None:
        if future.exception() is not None:
            print(f"[uia] warm-up read failed: {future.exception()}")

    _worker.submit(_read_front_window).add_done_callback(done)


# --- doing things to a control (phase 4) ---------------------------------------
# UIA "patterns" are the things a control says it can do. Their fixed ids:
INVOKE, EXPAND, SELECT, TOGGLE = 10000, 10005, 10010, 10015
# ...and the properties that say whether a control supports each one.
_AVAILABLE = {INVOKE: 30031, EXPAND: 30028, SELECT: 30036, TOGGLE: 30041}
_UIA_E_TIMEOUT = -2146233083  # 0x80131505: the app didn't answer within TransactionTimeout


def choose_action(kind: str, supported: set[int]) -> str | None:
    """
    How to "click" a control without the mouse, from what it supports:
    press (Invoke) for buttons and links, toggle for check boxes, select for
    tabs and list items, expand for drop-downs and menus, focus for text
    boxes. None = it supports none of them, so the real mouse must click.
    """
    if kind == "text box":
        return "focus"
    order = [("expand", EXPAND)] if kind == "drop-down" else []
    order += [("press", INVOKE), ("toggle", TOGGLE), ("select", SELECT), ("expand", EXPAND)]
    for action, pattern in order:
        if pattern in supported:
            return action
    return None


def _set_switch(switch, want: str) -> str:
    """
    Put a switch or check box in the state asked for, and report the state it
    really ended in. `switch` is its UIA toggle pattern: CurrentToggleState is
    0 (off), 1 (on) or 2 (half: "some of the boxes below are ticked").

    Pressing a switch only ever flips it, so "turn on Bluetooth" with Bluetooth
    already on used to turn it OFF. Reading it first makes the request mean what
    it says. Idea credit: Skyfall (Kamil Pyc, MIT, https://github.com/PycKamil/skyfall);
    the code here is written for Jarvis.
    """
    target = {"off": 0, "on": 1}[want]
    if switch.CurrentToggleState == target:
        return f"already {want}"
    for _ in range(2):  # twice, because a three-state box can pass through "half" on the way
        before = switch.CurrentToggleState
        switch.Toggle()
        deadline = time.monotonic() + 0.4  # the app redraws it a moment after the press
        while switch.CurrentToggleState == before and time.monotonic() < deadline:
            time.sleep(0.02)
        if switch.CurrentToggleState == target:
            return f"turned {want}"
        if switch.CurrentToggleState == before:
            break  # it isn't moving (locked, or asking something first): don't press again
    return f"pressed, but it isn't {want}"


def _act(control: Control, want: str | None = None) -> str | None:
    """Runs on the UIA thread. Returns what was done, or None when the mouse must do it."""
    from _ctypes import COMError

    uia = _uia
    element = control.element
    if isinstance(element, Far):
        return admin.ask("act", read=element.read, place=element.place, want=want)
    try:
        supported = {p for p, prop in _AVAILABLE.items() if element.GetCurrentPropertyValue(prop)}
        if want is not None and TOGGLE in supported:
            return _set_switch(element.GetCurrentPattern(TOGGLE).QueryInterface(uia.IUIAutomationTogglePattern), want)
        action = choose_action(control.kind, supported)
        if action is None:
            return None
        if action == "focus":
            element.SetFocus()
        else:
            interface, pattern, method = {
                "press": (uia.IUIAutomationInvokePattern, INVOKE, "Invoke"),
                "toggle": (uia.IUIAutomationTogglePattern, TOGGLE, "Toggle"),
                "select": (uia.IUIAutomationSelectionItemPattern, SELECT, "Select"),
                "expand": (uia.IUIAutomationExpandCollapsePattern, EXPAND, "Expand"),
            }[action]
            getattr(element.GetCurrentPattern(pattern).QueryInterface(interface), method)()
        return {"press": "pressed", "toggle": "toggled", "select": "selected", "expand": "opened",
                "focus": "put the cursor in"}[action]
    except COMError as e:
        if e.hresult == _UIA_E_TIMEOUT:
            # Some buttons open a dialog and keep the call waiting until it closes:
            # the press went through, the app is just busy.
            return "pressed (the app is still busy, maybe with a dialog it opened)"
        # Most often the control vanished or moved since it was read: the mouse can still click its spot.
        print(f"[uia] couldn't act on '{control.name}' through UIA ({e}); using the mouse")
        return None


def act(control: Control, want: str | None = None) -> str | None:
    """
    Click `control` without the mouse (see choose_action). None = use the real mouse.
    want: "on" or "off" for a switch or check box (see _set_switch).
    """
    return _worker.submit(_act, control, want).result(timeout=10)


def _focused_box() -> tuple[int, int, int, int]:
    if admin.ready() and admin.front_is_above():
        return tuple(admin.ask("focused_box"))
    r = _automation.GetFocusedElement().CurrentBoundingRectangle
    return r.left, r.top, r.right, r.bottom


def _focus_is_password() -> bool:
    if admin.ready() and admin.front_is_above():
        return admin.ask("focus_is_password")
    return bool(_automation.GetFocusedElement().CurrentIsPassword)


def focus_is_password() -> bool:
    """Is the field you'd type into a password box? (a few ms)"""
    return _worker.submit(_focus_is_password).result(timeout=10)


def focused_box() -> tuple[int, int, int, int]:
    """The box of whatever has the keyboard focus (the field you'd type into)."""
    return _worker.submit(_focused_box).result(timeout=10)
