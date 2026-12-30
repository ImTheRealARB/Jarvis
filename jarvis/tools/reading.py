"""
reading.py: reading what the user already has open: the page or document in
front (read_window), what they copied (read_clipboard), and the tabs of their
browser (browser_tabs).

Why not a screenshot: look_at_screen costs 2-4 s and shows only the visible
part. Programs hand their full text to screen readers, and reading it that way
took 0.12 s for a whole page in Brave (2026-12-30).

Why not use_browser for tabs: Browse only reaches tabs it opened itself. "Sort
my tabs" failed three times in the log because of that (2026-12-19).

Everything here is text other people may have written, so all three are in
approval.OUTSIDE_TEXT and PRIVATE_TEXT.
"""

import ctypes
import re
import time
from collections import Counter

from jarvis import config, privacy, stop
from jarvis.tools import desktop, uia
from jarvis.instant import DRY_RUN_PREFIX
from jarvis.tools.schema import tool

_MAX_TEXT = 8000  # characters sent to the model: about 2,000 tokens


# --- the window in front ---------------------------------------------------------
def read_window() -> str:
    """All the text of the page or document in front, also the part you'd have to scroll to."""
    hwnd = desktop._user32.GetForegroundWindow()
    if not hwnd:
        return "No window is in front."
    if privacy.is_private(hwnd):
        return "That's a password manager, so I don't read it."
    text = uia.window_text(hwnd, _MAX_TEXT + 1)
    title = desktop.front_window_title()
    if len(text) < 40:  # a picture, a scan, a game: nothing a screen reader could read either
        return f"'{title}' gives no readable text. Call look_at_screen instead."
    cut = "\n(The text goes on: this is only the start.)" if len(text) > _MAX_TEXT else ""
    return f"Text of '{title}':\n{text[:_MAX_TEXT]}{cut}"


# --- the clipboard ---------------------------------------------------------------
# Our own handles with declared functions (CLAUDE.md "ctypes rule").
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.OpenClipboard.argtypes = [ctypes.c_void_p]
_user32.GetClipboardData.argtypes = [ctypes.c_uint]
_user32.GetClipboardData.restype = ctypes.c_void_p
_user32.IsClipboardFormatAvailable.argtypes = [ctypes.c_uint]
_user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
_user32.RegisterClipboardFormatW.restype = ctypes.c_uint
_kernel32.GlobalLock.argtypes = _kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalLock.restype = ctypes.c_void_p
_CF_UNICODETEXT = 13
# Password managers put this mark next to a password they copy.
_SECRET_MARK = "ExcludeClipboardContentFromMonitorProcessing"


def read_clipboard() -> str:
    """The text the user copied last."""
    if _user32.IsClipboardFormatAvailable(_user32.RegisterClipboardFormatW(_SECRET_MARK)):
        return "What was copied is marked as secret (a password), so I don't read it."
    if not _user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
        return "There is no text on the clipboard."
    for _ in range(10):  # another program can hold it for a moment
        if _user32.OpenClipboard(None):
            break
        time.sleep(0.01)
    else:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        handle = _user32.GetClipboardData(_CF_UNICODETEXT)
        pointer = _kernel32.GlobalLock(handle) if handle else None
        if not pointer:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            text = ctypes.wstring_at(pointer)
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()
    cut = f"\n(Only the start: it is {len(text)} characters.)" if len(text) > _MAX_TEXT else ""
    return f"On the clipboard:\n{text[:_MAX_TEXT]}{cut}"


# --- browser tabs ----------------------------------------------------------------
def _fits(words: str, title: str) -> bool:
    """Is every word in this tab's title, as a whole word? ("x" is not in "Excel")"""
    return all(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", title, re.I) for w in words.split())


def _tabs() -> list[uia.Tab]:
    """The tabs of every open browser window."""
    return [t for hwnd in desktop._titles(set(desktop._BROWSERS)) for t in uia.tabs(hwnd)]


def _show(tab: uia.Tab) -> bool:
    """Bring this tab to the front. True once its window shows it."""
    uia.select_tab(tab)
    desktop._bring_to_front(tab.hwnd)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        # The window's title starts with the title of the tab it shows.
        if desktop._user32.GetForegroundWindow() == tab.hwnd and desktop.front_window_title().startswith(tab.title[:40]):
            return True
        time.sleep(0.02)
    return False


def browser_tabs(action: str, words: str = "") -> str:
    """List, switch to or close tabs the user has open."""
    tabs = _tabs()
    if not tabs:
        return "No browser window with tabs is open."
    if action == "list":
        return f"{len(tabs)} tabs are open:\n" + "\n".join(f"- {t.title}{' (showing)' if t.showing else ''}" for t in tabs)
    if action not in ("switch", "close"):
        return f"I don't know '{action}'. Choose list, switch or close."
    if not words.strip():  # "" would fit every tab
        return "Say which: words from the tab's title."
    found = [t for t in tabs if _fits(words, t.title)]
    if not found:
        return f"No open tab has '{words}' in its title. Open tabs:\n" + "\n".join(f"- {t.title}" for t in tabs)
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would {action}: {', '.join(t.title for t in found)}. Nothing was changed."
    if action == "switch":
        return f"Switched to {found[0].title}." if _show(found[0]) else f"Couldn't bring '{found[0].title}' to the front."
    closed = []
    for tab in found:
        # Checked right before the keys go out: Ctrl+W closes whatever is showing.
        if stop.requested() or not _show(tab):
            break
        desktop._send_keys(0x11, 0x57)  # Ctrl+W, so Ctrl+Shift+T brings it back
        closed.append(tab.title)
        time.sleep(0.05)  # the browser takes the tab out before the next one is chosen
    # "Closed" is only said once the tabs are really gone: a page can refuse
    # ("Leave site?"), and the browser takes a moment to update its list.
    before = Counter(t.title for t in tabs)
    deadline = time.monotonic() + 1.0
    while left := sum(max(0, now - (before[t] - closed.count(t))) for t, now in Counter(t.title for t in _tabs()).items()
                      if t in closed):
        if time.monotonic() > deadline:
            return f"Closed {len(closed) - left} of {len(found)} tabs. The page may be asking whether to leave it: tell the user."
        time.sleep(0.05)
    if len(closed) < len(found):
        return f"Only closed {len(closed)} of {len(found)} tabs: {', '.join(closed) or 'none'}."
    return f"Closed {len(closed)} tab{'s' if len(closed) != 1 else ''}."


TOOLS = [
    (
        tool(
            "read_window",
            "Read ALL the text of the page or document in front, also what isn't scrolled into view (0.1 s). Use it for "
            "'summarise this', 'what does this say', 'reply to this', instead of look_at_screen or opening the page again.",
        ),
        read_window,
    ),
    (tool("read_clipboard", "Read the text the user copied ('fix what I copied', then copy_to_clipboard)."), read_clipboard),
    (
        tool(
            "browser_tabs",
            "The tabs open in the user's own browser: list them, switch to one, or close every one whose title has "
            "these words ('close my YouTube tabs' = close, 'YouTube', without listing first). It can't move or group tabs: for 'sort my tabs', list them once, say in short what kinds "
            "there are and that you can't rearrange them. Close only what the user asked to close.",
            {
                "action": {"type": "string", "enum": ["list", "switch", "close"]},
                "words": {"type": "string", "description": "Words from the title, for switch and close"},
            },
            ["action"],
        ),
        browser_tabs,
    ),
]
