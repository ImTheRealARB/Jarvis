"""
clicking.py: the click tool. "Click Save", "open the Insert tab", "tick
'remember me'": Jarvis finds the control the same way point_at does
(tools/pointing.py: the control list, then the screenshot), the blue
cursor flies there so you can see what is about to be clicked, and then:

  1. Without the mouse, through UI Automation (tools/uia.py): the control
     is told to press, toggle, select, expand or take the focus, whichever
     it supports. Your mouse doesn't move, and it works even if another
     window overlaps the spot.
  2. With the real mouse, when the control supports none of those (or was
     found only by sight): the pointer jumps there, clicks (SendInput, the
     same Windows call a real mouse uses) and jumps straight back to where
     you left it. Not in background mode (JARVIS_BACKGROUND): there the
     click is reported as not done, and the mouse is never touched.

The quick way in (2026-12-19): the model already has the window's numbered
controls (tools/eyes.py), so it passes the number and no searching happens.
Searching by name costs one or two extra model calls (3-10 s).

The safety rule stays: a control whose name says it would send, buy, pay,
delete, post or submit is not clicked until you've said yes. The tool
refuses and tells the brain to ask; the brain calls it again with
confirmed=true only after your yes. That check is in code, so a
confused model can't skip it.
Idea credit: a list of risky button words that need consent comes from
Nus Companion's consent.js (Pranav Desu, Apache-2.0,
https://github.com/potlakai/nus-companion). The list and code here are
written for Jarvis.
"""

import ctypes
import re
import time
from ctypes import wintypes

from jarvis import approval, config
from jarvis.instant import DRY_RUN_PREFIX  # dry-run results start with it (JARVIS_DRY_RUN)
from jarvis.tools import eyes, pointing, uia
from jarvis.tools.schema import tool
from jarvis.tools.screen import front_window_title
from jarvis.voice import pointer

# Words in a control's name (or in what was asked for) that mean the click
# could do something hard to undo. Matched as whole words.
RISKY = re.compile(
    r"\b(send|buy|pay|purchase|order|checkout|check out|delete|remove|erase|discard|post|submit|publish|"
    r"transfer|uninstall|sign out|log out|overwrite|replace|confirm|approve|"
    # Added 2026-12-25 (audit, security 4). "empty" only counts with what it
    # empties; "order" above already covers "place order".
    r"trash|empty (?:the )?(?:recycle bin|trash)|format|factory reset|reset|deactivate|unsubscribe|subscribe|"
    r"book now)\b",
    re.I,
)


def needs_yes(*texts: str) -> str | None:
    """The first risky word in any of the texts, or None when the click is safe."""
    for text in texts:
        match = RISKY.search(text or "")
        if match:
            return match.group().lower()
    return None


# --- the real mouse ---------------------------------------------------------------
_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copy: see CLAUDE.md, "ctypes rule"


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]


_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.WindowFromPoint.argtypes = [wintypes.POINT]
_user32.WindowFromPoint.restype = ctypes.c_void_p
_user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_user32.GetAncestor.restype = ctypes.c_void_p
_user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowTextW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
_LEFTDOWN, _LEFTUP = 0x0002, 0x0004
_GA_ROOTOWNER = 3  # the main window a menu, dialog or child window belongs to


def _family(hwnd) -> tuple[int | None, int]:
    """(the main window `hwnd` belongs to, its program's process id): what makes two windows "the same app"."""
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return _user32.GetAncestor(hwnd, _GA_ROOTOWNER), pid.value


def _covered_by(x: int, y: int, hwnd: int) -> str | None:
    """
    The title of another program's window lying over pixel (x, y), or None when
    the spot really shows window `hwnd`.

    The control list says where a control is, not whether you can see it. A real
    mouse click lands on whatever is on top, so without this check a chat window
    or a pop-up over the button would get the click. Idea credit: Skyfall, see
    uia._set_switch.
    """
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # real pixels, as in _mouse_click
    try:
        top = _user32.WindowFromPoint(wintypes.POINT(x, y))
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))
    if not top:
        return None
    (top_main, top_pid), (main, pid) = _family(top), _family(hwnd)
    if top_main == main or top_pid == pid:
        return None  # the window itself, or its own menu or dialog
    title = ctypes.create_unicode_buffer(200)
    _user32.GetWindowTextW(top_main, title, 200)
    return title.value or "another window"


def _mouse_click(x: int, y: int) -> None:
    """Left-click real screen pixel (x, y), then put the mouse back where it was."""
    # Per-monitor DPI aware for this call only, so (x, y) means real pixels here too.
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        home = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(home))
        if not _user32.SetCursorPos(x, y):
            raise ctypes.WinError(ctypes.get_last_error())
        events = (_INPUT * 2)(_INPUT(0, _MOUSEINPUT(0, 0, 0, _LEFTDOWN, 0, 0)),
                              _INPUT(0, _MOUSEINPUT(0, 0, 0, _LEFTUP, 0, 0)))  # type 0 = mouse
        sent = _user32.SendInput(2, events, ctypes.sizeof(_INPUT))
        time.sleep(0.05)  # let the app see the click before the pointer leaves
        _user32.SetCursorPos(home.x, home.y)
        if sent != 2:
            raise RuntimeError(f"Windows accepted only {sent} of 2 mouse events")
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def _settle(title_before: str, limit: float = 0.3) -> None:
    """
    Wait until the window in front changes title (the click opened or switched
    something), or `limit` seconds pass, whichever is first. Most windows
    retitle within 0.3 s; a click that changes nothing still waits the full
    limit, so this is never slower than the fixed 0.3 s pause it replaced.
    """
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        time.sleep(0.02)
        if front_window_title() != title_before:
            return


# --- showing typing and key presses ------------------------------------------------
def focus_point(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """
    Where the cursor goes for typing: the middle of a small field (a search
    box), or just inside the top-left corner of a big one (a whole document,
    whose middle says nothing about where the text goes).
    """
    left, top, right, bottom = box
    if right - left <= 800 and bottom - top <= 120:
        return (left + right) // 2, (top + bottom) // 2
    return min(left + 24, right - 1), min(top + 24, bottom - 1)


def show_at_focus(label: str) -> None:
    """Fly the cursor to the field that has the keyboard focus, before typing or pressing keys."""
    # In a dry run the cursor is the only thing that happens, so it shows
    # even when "show the cursor when Jarvis clicks or types" is off.
    if not (config.CURSOR_SHOW_ACTIONS or config.DRY_RUN):
        return
    from _ctypes import COMError

    try:
        box = uia.focused_box()
    except (COMError, OSError, RuntimeError, TimeoutError) as e:
        # Only the picture is lost: the typing itself must still happen.
        print(f"[click] couldn't find the focused field to show the cursor ({e})")
        return
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return  # nothing visible has the focus (e.g. the desktop)
    # Not waited on: the keys go in while the cursor flies there. The focus
    # decides where typing lands, not the cursor picture, so waiting for it to
    # land only added about 0.34 s to every type_text and press_keys.
    pointer.point(*focus_point(box), label)


# --- the tool ----------------------------------------------------------------------
def _find(target: str, number: int | None) -> pointing.Found | None:
    """By its number in the list the model was shown (instant), else by searching for its name (a model call or two)."""
    if number is not None and (hit := eyes.control(int(number), target)) is not None:
        return pointing.found_control(*hit)
    return pointing.find(target)


def click(target: str, number: int | None = None, want: str | None = None) -> str:
    started = time.monotonic()
    if want not in ("on", "off"):
        want = None  # not a switch (or a value the model made up): an ordinary click
    found = _find(target, number)
    if found is None:
        return f"Couldn't find '{target}' on the screen, so nothing was clicked. Tell the user."
    name = found.control.name if found.control else ""

    risky = needs_yes(name, target)
    if config.DRY_RUN:
        # Show where, say what, click nothing. A risky click isn't asked
        # about either: there is nothing to approve when nothing happens.
        pointer.point(found.x, found.y, found.label)
        ask = " For real, it would ask the user first." if risky else ""
        print(f"[click] dry run: {target!r} -> {found.description}")
        return f"{DRY_RUN_PREFIX}would click {found.description}.{ask} Nothing was clicked."
    # Only YOUR yes counts, and only for the control the question named. There
    # used to be a confirmed=true argument, but the model filled that in, so a
    # web page could talk it into approving its own click (AUDIT-2026-12-17 H1).
    if risky and not approval.covers(name or target):
        pointer.point(found.x, found.y, found.label)  # show what would be clicked while asking
        return approval.request(f'Shall I click "{name or target}" ({found.description})?')

    if config.CURSOR_SHOW_ACTIONS:
        # Not waited on (it was, up to 1 s for every click): the cursor flies there
        # while the click happens. Risky clicks don't get here without your yes.
        pointer.point(found.x, found.y, found.label)
    title_before = front_window_title()  # read BEFORE the click, so _settle can see it change
    how = uia.act(found.control, want) if found.control else None
    if how is not None and how.startswith("already "):
        print(f"[click] {target!r}: {found.description} is {how}, not pressed")
        return f"{how.capitalize()}: {found.description}. Nothing was clicked."
    if how is not None and how.startswith("pressed, but"):
        return f"Not done: {found.description} was {how}. It may be locked, or the app may be asking something first."
    if how is None:
        if config.BACKGROUND:
            # Background mode (JARVIS_BACKGROUND): your mouse is never taken.
            # This control can only be clicked with it (or was found only by
            # sight), so say so instead of quietly grabbing the pointer.
            print(f"[click] background mode: {target!r} needs the mouse, not clicked")
            return (f"Couldn't click {found.description} without the mouse, and background mode keeps the "
                    "mouse the user's, so nothing was clicked. Tell the user: they can click it themselves, "
                    "or turn background mode off in Settings.")
        if found.control and found.hwnd and (cover := _covered_by(found.x, found.y, found.hwnd)):
            print(f"[click] {target!r} is under {cover!r}, not clicked")
            return (f"Couldn't click {found.description}: '{cover}' is on top of it, so nothing was clicked. "
                    "Tell the user, or bring the right window to the front first.")
        _mouse_click(found.x, found.y)
        how = "clicked (with the mouse)"
    _settle(title_before)  # so the report below names the window the click led to
    print(f"[click] {target!r} -> {how} {found.description} in {time.monotonic() - started:.1f}s")
    if want and how != f"turned {want}":
        # Clicked, but this control doesn't tell Windows whether it is on, so
        # "Done" would be a guess. Not starting with "Done: " hands it back to the model.
        return (f"Clicked {found.description}, but couldn't read whether it is {want} now. "
                "Look at the screen before telling the user it is.")
    return f"Done: {how} {found.description}. Window in front now: '{front_window_title()}'."


TOOLS = [
    (
        tool(
            "click",
            "Click a button, tab, link, menu item, text box or check box in the window in front. Give its "
            "number from the numbered list of the window (instant). If it isn't on the list, leave the "
            "number out and describe it: click then searches the screen for it (3+ s). Clicks that would "
            "send, buy, pay, delete, post or submit ask the user for a yes by themselves. To turn a switch or "
            "check box on or off, also give `want`: it is only pressed if it isn't that way already.",
            {
                "target": {"type": "string", "description": "Its name as listed, or what it is in plain words"},
                "number": {"type": "integer", "description": "Its number in the list of the window in front"},
                "want": {"type": "string", "enum": ["on", "off"], "description": "Switches and check boxes only"},
            },
            ["target"],
        ),
        click,
    ),
]
