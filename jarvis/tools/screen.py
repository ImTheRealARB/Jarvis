"""
screen.py: lets Jarvis SEE the laptop screen.

look_at_screen():
  1. takes a screenshot (Pillow's ImageGrab) of the monitor with the
     window in front (or of both monitors if asked),
  2. resizes it cleanly (LANCZOS) and keeps it as high-clarity 4:4:4 JPEG,
  3. brain.py attaches it to the next message (picture()), so the brain sees
     the screen with its own eyes.
Until 2026-12-19 a second model looked instead and described the screen in
words, which the brain then read: one extra model call (2-3 s) for every look,
and the brain only knew what that description happened to mention.

Screenshots are taken only when the model asks or when you press the
hotkey / click the capsule (never on a timer), and they are not saved to disk.

The screenshot at the press: when you start talking, capture_at_press()
grabs the screen (about 50 ms) and keeps it in memory. That is the screen
you were looking at when you asked, so the first look_at_screen of that
request uses it instead of a new one taken seconds later (by then Jarvis's
own HUD or a changed page may be in the way). It is dropped as soon as
Jarvis does anything that can change the screen, and when the
conversation ends. Jarvis's own HUD uses WDA_EXCLUDEFROMCAPTURE so
it never blocks what is on your screen.
"""

import base64
import ctypes
import io
import threading
import time

from PIL import Image, ImageGrab

from jarvis import privacy
from jarvis.tools import grab
from jarvis.tools.schema import tool

# Longest side of the image we send. 1920 keeps spreadsheet-sized text
# readable; bigger images cost more and take longer.
_MAX_SIDE = 1920

_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copy: see CLAUDE.md, "ctypes rule"
# 64-bit Windows handle & pointer signatures so ctypes never chops handles in half.
_user32.GetForegroundWindow.restype = ctypes.c_void_p
_user32.GetForegroundWindow.argtypes = []
_user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.MonitorFromWindow.restype = ctypes.c_void_p
_user32.MonitorFromWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_user32.GetMonitorInfoW.restype = ctypes.c_bool
_user32.GetSystemMetrics.argtypes = [ctypes.c_int]
_user32.GetSystemMetrics.restype = ctypes.c_int


def front_window_title() -> str:
    """Title of the window the user is looking at (the one in front)."""
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = _user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", ctypes.c_ulong)]


def front_monitor_box() -> tuple[int, int, int, int]:
    """
    (left, top, right, bottom) of the monitor showing the window in front,
    in real pixels. Why: with two monitors side by side (3840 x 1083
    together), shrinking both into one 1920-wide image halved the text size
    and the vision model misread it; one monitor at full size reads cleanly.
    """
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # -4 = per-monitor aware v2
    try:
        monitor = _user32.MonitorFromWindow(_user32.GetForegroundWindow(), 2)  # 2 = nearest monitor
        info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
        if not _user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            raise RuntimeError("Windows didn't say which monitor the front window is on")
        r = info.rcMonitor
        return r.left, r.top, r.right, r.bottom
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


# The screen at the moment you pressed: (whole desktop image, front
# monitor's box in desktop pixels, desktop's top-left corner). Guarded by a
# lock because the press thread writes it while the brain thread reads it.
_press: tuple[Image.Image, tuple[int, int, int, int], tuple[int, int]] | None = None
_press_lock = threading.Lock()


def _desktop_origin() -> tuple[int, int]:
    """Top-left of the whole desktop. Negative when a monitor sits left of or above the main one."""
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        return _user32.GetSystemMetrics(76), _user32.GetSystemMetrics(77)  # SM_X/YVIRTUALSCREEN
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def grab_front_monitor() -> Image.Image:
    """The monitor with the window in front, as it may be sent: password managers are black (privacy.py)."""
    box = front_monitor_box()
    return privacy.hide(ImageGrab.grab(bbox=box, all_screens=True), box[:2])


def capture_at_press() -> None:
    """Grab the whole desktop now and keep it for this request (memory only)."""
    global _press
    box = front_monitor_box()
    origin = _desktop_origin()
    # Hidden now, not when it is sent: by then the windows may have moved.
    # grab.desktop, not ImageGrab: this runs while the capsule opens and a typed
    # request is on its way, and ImageGrab would hold both up.
    image = privacy.hide(grab.desktop(), origin)
    with _press_lock:
        _press = (image, box, origin)


def forget_press_capture() -> None:
    """Drop the press-time screenshot (the screen may have changed, or the conversation ended)."""
    global _press
    with _press_lock:
        _press = None


def _take_press_capture(all_monitors: bool) -> Image.Image | None:
    """The press-time screenshot (cropped to the front monitor unless all_monitors), used once."""
    global _press
    with _press_lock:
        press, _press = _press, None
    if press is None:
        return None
    image, (left, top, right, bottom), (ox, oy) = press
    if all_monitors:
        return grab.true_colours(image)
    # The grab starts at the desktop's top-left, so shift the monitor box by it.
    return grab.true_colours(image.crop((left - ox, top - oy, right - ox, bottom - oy)))


def _screenshot_jpeg(all_monitors: bool) -> str:
    """The screen as a base64 JPEG (in memory only, never on disk)."""
    image = _take_press_capture(all_monitors)
    if image is not None:
        print("[screen] using the screenshot taken when you pressed")
    elif all_monitors:
        image = privacy.hide(ImageGrab.grab(all_screens=True), _desktop_origin())
    else:
        image = grab_front_monitor()
    image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    # Quality 80 + subsampling=0 (4:4:4 chroma) keeps coloured spreadsheet/UI text razor-sharp.
    image.convert("RGB").save(buffer, "JPEG", quality=80, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode()


# The newest screenshot the brain asked for, until something changes the screen.
_picture: str | None = None


def picture() -> str | None:
    """The screenshot to show the brain with this round (base64 JPEG), or None."""
    return _picture


def forget_picture() -> None:
    """Out of date: Jarvis acted, or a new request began."""
    global _picture
    _picture = None


def look_at_screen(all_monitors: bool = False) -> str:
    global _picture
    started = time.monotonic()
    _picture = _screenshot_jpeg(all_monitors)
    print(f"[timing] look_at_screen {time.monotonic() - started:.1f}s")
    return f"Screenshot taken, with '{front_window_title()}' in front. It is attached below: answer from it."


TOOLS = [
    (
        tool(
            "look_at_screen",
            "See the laptop screen: you get a screenshot to look at. Use it when you need what the list of "
            "controls can't tell you: 'what's this', 'read this', 'what am I looking at', pictures, charts, "
            "long text. Not needed before a click on something that is on the list.",
            {
                "all_monitors": {
                    "type": "boolean",
                    "description": "Look at both monitors (less detail). Default: only the monitor with the window in front.",
                },
            },
            [],
        ),
        look_at_screen,
    ),
]
