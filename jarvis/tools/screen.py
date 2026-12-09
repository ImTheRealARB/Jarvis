"""
screen.py: lets Jarvis SEE the laptop screen.

look_at_screen(question):
  1. takes a screenshot (Pillow's ImageGrab) of the monitor with the
     window in front (or of both monitors if asked),
  2. resizes it cleanly (LANCZOS) and sends it as high-clarity 4:4:4 JPEG
     to the vision model (config.VISION_MODEL) over the shared OpenCode Go
     TLS pool (jarvis/llm.py),
  3. returns that model's answer as plain text so brain.py stays text-only.

Screenshots are taken only when the model asks (never on a timer), and
they are not saved to disk. Jarvis's own HUD uses WDA_EXCLUDEFROMCAPTURE so
it never blocks what is on your screen.
"""

import base64
import ctypes
import io
import time
import uuid

from PIL import Image, ImageGrab

from jarvis import config
from jarvis.llm import client as _client
from jarvis.tools.schema import tool

# OpenCode Go rejects requests without a session header; one id per run is fine.
_SESSION = str(uuid.uuid4())

# Longest side of the image we send. 1920 keeps spreadsheet-sized text
# readable; bigger images cost more and take longer.
_MAX_SIDE = 1920

_user32 = ctypes.windll.user32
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


def front_window_title() -> str:
    """Title of the window Ankith is looking at (the one in front)."""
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


def _front_monitor_box() -> tuple[int, int, int, int]:
    """
    (left, top, right, bottom) of the monitor showing the window in front,
    in real pixels. Why: Ankith has two monitors side by side (3840 x 1083
    together). Shrinking both into one 1920-wide image halved the text size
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


def _screenshot_jpeg(all_monitors: bool) -> str:
    """The screen as a base64 JPEG (in memory only, never on disk)."""
    if all_monitors:
        image = ImageGrab.grab(all_screens=True)
    else:
        image = ImageGrab.grab(bbox=_front_monitor_box(), all_screens=True)
    image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    # Quality 80 + subsampling=0 (4:4:4 chroma) keeps coloured spreadsheet/UI text razor-sharp.
    image.convert("RGB").save(buffer, "JPEG", quality=80, subsampling=0)
    return base64.b64encode(buffer.getvalue()).decode()


def look_at_screen(question: str, all_monitors: bool = False) -> str:
    started = time.monotonic()
    title = front_window_title()
    image = _screenshot_jpeg(all_monitors)
    reply = _client.chat.completions.create(
        model=config.VISION_MODEL,
        extra_headers={"x-opencode-session": _SESSION},
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "This is a screenshot of a Windows laptop. Answer the question "
                            "factually and briefly, from what is visible only. Quote exact text "
                            "and numbers where they matter. If you can't see it, say so.\n\n"
                            f"Question: {question}"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
                ],
            }
        ],
    )
    answer = (reply.choices[0].message.content or "").strip()
    if not answer:  # fail loudly: an empty answer must not read as "nothing there"
        raise RuntimeError(f"the vision model ({config.VISION_MODEL}) returned no answer")
    print(f"[timing] look_at_screen {time.monotonic() - started:.1f}s")
    return f"Window in front: '{title}'. What the screen shows: {answer}"


TOOLS = [
    (
        tool(
            "look_at_screen",
            "See what is on the laptop screen right now and answer a question about it. "
            "Use it whenever the screen matters: 'what's this', 'read this', 'what am I looking at', "
            "and to CHECK clicks or complex typing before you tell Ankith it's done. "
            "Ask a specific question, e.g. 'Which cells in column B show an error?'.",
            {
                "question": {"type": "string", "description": "What you want to know about the screen"},
                "all_monitors": {
                    "type": "boolean",
                    "description": "Look at both monitors (less detail). Default: only the monitor with the window in front.",
                },
            },
            ["question"],
        ),
        look_at_screen,
    ),
]
