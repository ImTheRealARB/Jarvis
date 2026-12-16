"""
pointer.py: Jarvis's ghost cursor. A small cyan targeting reticle (four
corner brackets round a centre dot, Reactor design 2026-12-16; it was an
arrow before) with a label flies to a spot on the screen to show you where
something is ("where's the save button?"). It never moves or clicks your
real mouse.

What the window is (plain Win32 through ctypes, not tkinter):
  - WS_EX_LAYERED + UpdateLayeredWindow: the window's pixels come straight
    from an image with an alpha (see-through) channel, so the reticle has
    soft edges and everything around it is invisible.
  - WS_EX_TRANSPARENT: clicks pass through it to the app underneath.
  - WS_EX_NOACTIVATE + WS_EX_TOOLWINDOW: it never takes focus and never
    shows in the taskbar or Alt+Tab.
  - WDA_EXCLUDEFROMCAPTURE: screenshots, including Jarvis's own
    look_at_screen, don't see it (the HUD does the same).
It is a small window that moves, not a see-through layer over both
monitors: moving a 300 x 60 window is cheap, while repainting 3840 x 1083
pixels 120 times a second is not.

Pixels: this window's thread is per-monitor DPI aware (v2), so every
coordinate here is a real screen pixel, the same units UI Automation
boxes and screenshots use. On a monitor scaled to 150% the reticle is drawn
1.5 times bigger so it looks the same size as on a 100% monitor.

Its own thread: Windows delivers a window's messages to the thread that
made it, and that thread must keep reading them. Other threads talk to it
only through a queue (point / release / hide).

How it moves: from where it is (or from your mouse, if it was hidden)
along a curved path (a quadratic Bezier: a line bent toward a control
point off to the side), eased so it speeds up and slows down, in 0.25 to
0.45 s depending on the distance. It fades a second after Jarvis has
finished answering, and vanishes at once when you press stop.

Marks (phase 6): the same thread owns a second window of the same kind for
on-screen marks (rings, boxes, arrows, numbered steps; drawn by marks.py).
It holds one still picture just big enough for all the marks, so it is
repainted only while fading in or out. tools/marking.py decides when they
go (your click, or 8 s); stop removes them at once with the cursor.

Credit: a cursor that flies along a curve to what the model points at,
with a label bubble, is Clicky's idea (Farza, MIT,
https://github.com/farzaa/clicky). This code is written for Jarvis.
"""

import ctypes
import itertools
import math
import queue
import threading
import time
from ctypes import wintypes

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from jarvis import stop
from jarvis.voice import marks, style
from jarvis.voice.glitches import GlitchLog

# The reticle is cyan: everything Jarvis does on screen is the accent (style.py).
ACCENT = style.ACCENT
FRAME_SECONDS = 1 / 120  # animation step while moving or fading
FADE_IN_SECONDS = 0.12
FADE_OUT_SECONDS = 0.3
LINGER_SECONDS = 1.0  # stays this long after Jarvis finishes answering


# --- the maths (pure, tested in tests/test_pointing.py) --------------------
def ease(t: float) -> float:
    """
    Ease out (cubic): leaves at full speed, slows into a gentle landing. 0 -> 0, 1 -> 1.
    Not ease-in-out: that spends its first third barely moving, so the cursor
    seems to hesitate before every action. Starting fast reads as responsive.
    """
    t = min(1.0, max(0.0, t))
    return 1 - (1 - t) ** 3


def flight_seconds(start: tuple[float, float], end: tuple[float, float]) -> float:
    """
    0.12 s for a short hop, up to 0.25 s across both monitors: still easy to
    follow, but short enough that a click waiting on it feels immediate.
    (Was 0.25 to 0.45 s, about 0.15 s more per click; measured 2026-12-16.)
    """
    return min(0.25, 0.12 + math.dist(start, end) / 12000)


def curve(start: tuple[float, float], end: tuple[float, float], t: float) -> tuple[float, float]:
    """
    Point at fraction t (0..1) along a gentle arc from start to end. The arc's
    control point sits off the middle of the straight line, at a right angle
    to it, by a fifth of the distance; it always bows upward on screen.
    """
    (x0, y0), (x2, y2) = start, end
    dx, dy = x2 - x0, y2 - y0
    length = math.hypot(dx, dy)
    if length < 1:
        return float(x2), float(y2)
    nx, ny = -dy / length, dx / length  # a unit vector at a right angle to the line
    if ny > 0:  # screen y grows downward: flip so the bow is upward
        nx, ny = -nx, -ny
    cx, cy = (x0 + x2) / 2 + nx * length * 0.2, (y0 + y2) / 2 + ny * length * 0.2
    u = 1 - t
    return u * u * x0 + 2 * u * t * cx + t * t * x2, u * u * y0 + 2 * u * t * cy + t * t * y2


def fade_level(now: float, shown_at: float, fade_at: float | None) -> tuple[float, bool, bool]:
    """
    (opacity 0..1, still changing?, finished fading out?) for something that
    appeared at `shown_at` and, if `fade_at` is set, started fading then.
    Zero means "gone" only while fading out: the first fade-in frame is zero too
    (treating that as gone once hid new marks the instant they appeared).
    """
    alpha = min(1.0, (now - shown_at) / FADE_IN_SECONDS)
    changing = alpha < 1.0
    if fade_at is None:
        return alpha, changing, False
    alpha = min(alpha, 1 - (now - fade_at) / FADE_OUT_SECONDS)
    return max(0.0, alpha), alpha > 0, alpha <= 0


def label_side(tip: tuple[int, int], size: tuple[int, int], monitor: tuple[int, int, int, int]) -> tuple[bool, bool]:
    """
    Whether the label must go left of the reticle and/or above it, so that a
    sprite of `size` with its centre (the tip) at `tip` stays on the monitor.
    """
    x, y = tip
    width, height = size
    return x + width > monitor[2], y + height > monitor[3]


# --- the picture -------------------------------------------------------------
# The reticle, in units of a 100% monitor's pixels, centred on the tip (0, 0):
# four L-shaped corner brackets round a centre dot, the "locked on" sign of a
# film-style heads-up display. A reticle says "this spot" more precisely than
# an arrow, because the target sits in its middle rather than under a tip.
_RETICLE = 14.0   # half the reticle's width: each corner bracket sits this far from the centre
_ARM = 7.0        # how long each arm of a bracket is
_LINE = 2.2       # bracket line width
_DOT = 2.4        # the centre dot's radius
_PAD = 6  # room around the drawing for its shadow


def _font(size: int) -> ImageFont.FreeTypeFont:
    # Bahnschrift (the HUD's font) ships with every copy of Windows 10 and 11.
    return ImageFont.truetype("bahnschrift.ttf", size)


def _brackets(tip: tuple[float, float], k: float) -> list[list[tuple[float, float]]]:
    """The four corner brackets as polylines (arm, corner, arm), around `tip`, at scale k."""
    cx, cy = tip
    h, a = _RETICLE * k, _ARM * k
    return [[(cx + sx * (h - a), cy + sy * h), (cx + sx * h, cy + sy * h), (cx + sx * h, cy + sy * (h - a))]
            for sx in (-1, 1) for sy in (-1, 1)]


def render(label: str, scale: float, flip_x: bool = False, flip_y: bool = False) -> tuple[Image.Image, tuple[int, int]]:
    """
    The cursor picture (RGBA) and where its centre (the tip) is inside it.
    The label sits right of the reticle and just below its centre, or flips
    left / up near a monitor's edge so it stays on screen.
    """
    ss = 4  # draw 4x bigger, then shrink: smooth (anti-aliased) edges
    k = scale * ss
    font = _font(round(13 * k))
    ascent_top, text_bottom = font.getbbox("Ag")[1], font.getbbox("Ag")[3]
    pad_x, pad_y = 9 * k, 5 * k
    bubble_w = font.getbbox(label)[2] + 2 * pad_x
    bubble_h = text_bottom - ascent_top + 2 * pad_y
    reach = (_RETICLE + _LINE) * k  # how far the reticle reaches from its centre

    # Lay everything out around the tip at (0, 0), in drawing pixels.
    bx = -bubble_w - reach - 6 * k if flip_x else reach + 6 * k  # clear of the reticle either way
    by = -bubble_h - 2 * k if flip_y else 2 * k
    left = min(-reach, bx) - _PAD * k
    top = min(-reach, by) - _PAD * k
    right = max(reach, bx + bubble_w) + _PAD * k
    bottom = max(reach, by + bubble_h) + _PAD * k
    # Shift so the top-left corner is (0, 0); the tip moves with it.
    tip = (-left, -top)
    bubble = (bx - left, by - top)
    width, height = math.ceil(right - left), math.ceil(bottom - top)
    width, height = width + (-width) % ss, height + (-height) % ss  # whole pixels after shrinking

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    brackets = _brackets(tip, k)
    dot = (tip[0] - _DOT * k, tip[1] - _DOT * k, tip[0] + _DOT * k, tip[1] + _DOT * k)

    # Soft shadow under everything, so it reads on white pages and dark ones.
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    offset = 1.5 * k
    for line in brackets:
        sd.line([(x + offset, y + offset) for x, y in line], fill=(0, 0, 0, 130), width=round(_LINE * 2.4 * k))
    sd.ellipse([v + offset for v in dot], fill=(0, 0, 0, 130))
    sd.rounded_rectangle(
        (bubble[0] + offset, bubble[1] + offset, bubble[0] + bubble_w + offset, bubble[1] + bubble_h + offset),
        radius=3 * k, fill=(0, 0, 0, 110),
    )
    image = Image.alpha_composite(image, shadow.filter(ImageFilter.GaussianBlur(2.5 * k)))

    draw = ImageDraw.Draw(image)
    # An ink casing under the cyan lines keeps them readable on white pages
    # and on blue or teal app content alike.
    for line in brackets:
        draw.line(line, fill=style.INK + (230,), width=round(_LINE * 2.2 * k), joint="curve")
    for line in brackets:
        draw.line(line, fill=ACCENT + (255,), width=round(_LINE * k), joint="curve")
    draw.ellipse(dot, fill=ACCENT + (255,), outline=style.INK + (255,), width=max(1, round(1.2 * k)))
    style.chip(draw, (bubble[0], bubble[1], bubble[0] + bubble_w, bubble[1] + bubble_h),
               radius=3 * k, bar=style.CHIP_BAR * k)
    # getbbox's top is the gap above the tallest letter; subtract it so the text sits centred.
    draw.text((bubble[0] + pad_x, bubble[1] + pad_y - ascent_top), label, font=font, fill=style.TEXT + (255,))

    final = image.resize((width // ss, height // ss), Image.Resampling.LANCZOS)
    return final, (round(tip[0] / ss), round(tip[1] / ss))


def _premultiplied_bgra(image: Image.Image) -> bytes:
    """Windows wants each pixel as blue, green, red, alpha, with colour already multiplied by alpha."""
    rgba = np.asarray(image, dtype=np.uint16)
    alpha = rgba[..., 3:4]
    out = np.empty(rgba.shape, dtype=np.uint8)
    out[..., :3] = (rgba[..., 2::-1] * alpha // 255).astype(np.uint8)  # RGB -> BGR, premultiplied
    out[..., 3] = rgba[..., 3]
    return out.tobytes()


# --- Win32 ------------------------------------------------------------------
# Our own handles to the Windows libraries, not the shared ctypes.windll ones:
# argtypes set on ctypes.windll.user32 apply to the whole process, so ours
# would overwrite (and break) the ones screen.py and indicator.py set on the
# same functions. use_last_error keeps Windows' error code for WinError.
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_shcore = ctypes.WinDLL("shcore", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def _error() -> OSError:
    """Windows' own error for the call that just failed, as a Python exception."""
    return ctypes.WinError(ctypes.get_last_error())

LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON),
    ]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD)]


# 64-bit-safe signatures: without them ctypes passes handles as 32-bit ints.
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.DefWindowProcW.restype = LRESULT
_user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
_user32.RegisterClassExW.restype = wintypes.ATOM
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE), wintypes.HDC,
    ctypes.POINTER(wintypes.POINT), wintypes.COLORREF, ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
]
_user32.UpdateLayeredWindow.restype = wintypes.BOOL
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, wintypes.UINT]
_user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
_user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
_user32.MonitorFromPoint.restype = wintypes.HMONITOR
_user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetDC.argtypes = [wintypes.HWND]
_user32.GetDC.restype = wintypes.HDC
_user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
_user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
_shcore.GetDpiForMonitor.argtypes = [wintypes.HMONITOR, ctypes.c_int, ctypes.POINTER(wintypes.UINT),
                                     ctypes.POINTER(wintypes.UINT)]
_gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi32.CreateCompatibleDC.restype = wintypes.HDC
_gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                    wintypes.HANDLE, wintypes.DWORD]
_gdi32.CreateDIBSection.restype = wintypes.HBITMAP
_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi32.SelectObject.restype = wintypes.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE

_WS_POPUP = 0x80000000
_WS_EX = 0x00080000 | 0x00000020 | 0x00000008 | 0x00000080 | 0x08000000  # LAYERED|TRANSPARENT|TOPMOST|TOOLWINDOW|NOACTIVATE
_WM_DPICHANGED = 0x02E0
_ULW_ALPHA = 2
_SWP_NOACTIVATE_NOMOVE_NOSIZE = 0x0010 | 0x0002 | 0x0001
_HWND_TOPMOST = wintypes.HWND(-1)
_SW_HIDE, _SW_SHOWNOACTIVATE = 0, 4
_ERROR_CLASS_ALREADY_EXISTS = 1410


def _monitor_at(x: int, y: int) -> tuple[tuple[int, int, int, int], float]:
    """(box of the monitor under the point, its scale: 1.0 at 100%, 1.5 at 150%)."""
    monitor = _user32.MonitorFromPoint(wintypes.POINT(x, y), 2)  # 2 = nearest monitor
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not _user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise _error()
    dpi_x, dpi_y = wintypes.UINT(), wintypes.UINT()
    _shcore.GetDpiForMonitor(monitor, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))  # 0 = effective DPI
    r = info.rcMonitor
    return (r.left, r.top, r.right, r.bottom), dpi_x.value / 96


def _window_proc(hwnd, msg, wparam, lparam):
    if msg == _WM_DPICHANGED:
        return 0  # we size the picture ourselves; don't let Windows stretch it
    return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)


# Kept at module level: Windows calls it for as long as the windows live, and
# ctypes would free it (and crash) if nothing in Python still referenced it.
_PROC = _WNDPROC(_window_proc)


def _register_class() -> wintypes.HINSTANCE:
    """
    Register the window "class" (Windows' template for windows: which
    function handles their messages) once; both windows are made from it.
    Runs on the pointer thread, which must be per-monitor DPI aware first:
    a window keeps the DPI mode of the thread that made it.
    """
    _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor aware v2
    instance = _kernel32.GetModuleHandleW(None)
    cls = _WNDCLASSEXW(cbSize=ctypes.sizeof(_WNDCLASSEXW), lpfnWndProc=_PROC, hInstance=instance,
                       lpszClassName="JarvisPointer")
    if not _user32.RegisterClassExW(ctypes.byref(cls)):
        error = ctypes.get_last_error()
        # A class belongs to the whole program, not to the thread that
        # registered it. When the pointer thread is started again after a
        # crash (see _ensure_thread), the class from the first run is still
        # there and still usable, so "already exists" is fine. Any other
        # refusal is a real error.
        if error != _ERROR_CLASS_ALREADY_EXISTS:
            raise ctypes.WinError(error)
    return instance


class _Window:
    """One layered window (the cursor, or the marks). Every method runs on the pointer thread."""

    def __init__(self, instance: wintypes.HINSTANCE, title: str) -> None:
        self.hwnd = _user32.CreateWindowExW(_WS_EX, "JarvisPointer", title, _WS_POPUP,
                                            0, 0, 1, 1, None, None, instance, None)
        if not self.hwnd:
            raise _error()
        _user32.SetWindowDisplayAffinity(self.hwnd, 0x00000011)  # WDA_EXCLUDEFROMCAPTURE
        self._screen_dc = _user32.GetDC(None)
        self._dc = _gdi32.CreateCompatibleDC(self._screen_dc)
        self._bitmap = None
        self.tip = (0, 0)  # where the reticle centre (the tip) is inside the picture
        self.size = (1, 1)

    def set_picture(self, image: Image.Image, tip: tuple[int, int], at: tuple[float, float], alpha: float) -> None:
        """Swap in a new picture (32-bit, see-through) with its tip at screen point `at`."""
        width, height = image.size
        header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=width,
                                   biHeight=-height, biPlanes=1, biBitCount=32)  # negative height: rows top-down
        bits = ctypes.c_void_p()
        bitmap = _gdi32.CreateDIBSection(self._screen_dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
        if not bitmap:
            raise _error()
        data = _premultiplied_bgra(image)
        ctypes.memmove(bits, data, len(data))
        _gdi32.SelectObject(self._dc, bitmap)
        if self._bitmap:
            _gdi32.DeleteObject(self._bitmap)
        self._bitmap = bitmap
        self.tip, self.size = tip, (width, height)
        self._update(at, alpha, with_picture=True)

    def move(self, at: tuple[float, float], alpha: float) -> None:
        self._update(at, alpha, with_picture=False)

    def _update(self, at, alpha: float, with_picture: bool) -> None:
        where = wintypes.POINT(round(at[0]) - self.tip[0], round(at[1]) - self.tip[1])
        blend = _BLENDFUNCTION(0, 0, max(0, min(255, round(alpha * 255))), 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        if with_picture:
            size = wintypes.SIZE(*self.size)
            ok = _user32.UpdateLayeredWindow(self.hwnd, self._screen_dc, ctypes.byref(where), ctypes.byref(size),
                                             self._dc, ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend),
                                             _ULW_ALPHA)
        else:  # same picture: only the position and fade change
            ok = _user32.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(where), None, None, None, 0,
                                             ctypes.byref(blend), _ULW_ALPHA)
        if not ok:
            raise _error()

    def show(self) -> None:
        _user32.ShowWindow(self.hwnd, _SW_SHOWNOACTIVATE)
        # Back on top of other always-on-top windows (the HUD) every time it appears.
        _user32.SetWindowPos(self.hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOACTIVATE_NOMOVE_NOSIZE)

    def hide(self) -> None:
        _user32.ShowWindow(self.hwnd, _SW_HIDE)


def _pump_messages() -> None:
    msg = wintypes.MSG()
    while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):  # 1 = PM_REMOVE
        _user32.TranslateMessage(ctypes.byref(msg))
        _user32.DispatchMessageW(ctypes.byref(msg))


# --- the pointer thread --------------------------------------------------------
_commands: queue.Queue = queue.Queue()
_thread: threading.Thread | None = None
_start_lock = threading.Lock()
# Windows refuses drawing calls now and then (screen locked, UAC prompt,
# sleep/resume, a monitor plugged in or out). Each refusal skips one command
# or one frame; this logs it once a minute at most (see glitches.py).
_glitches = GlitchLog("pointer")


def _run() -> None:
    instance = _register_class()
    window = _Window(instance, "Jarvis pointer")
    marks_window = _Window(instance, "Jarvis marks")
    # The marks' state, apart from the cursor's: they come and go on their own.
    marks_visible = False
    marks_token = 0  # which show_marks call is on screen; a stale clear_marks is ignored
    marks_origin = (0.0, 0.0)  # screen pixel of the picture's top-left corner
    marks_shown_at = 0.0
    marks_fade_at = None
    marks_animating = False  # fading in or out: wake every frame
    marks_painted_alpha = 0.0  # the fade level last sent to Windows
    visible = False
    position = (0.0, 0.0)  # where the tip is now
    alpha = 0.0
    flight = None  # (start, end, started_at, seconds) while flying
    shown_at = 0.0
    fade_at = None  # when to start fading out
    landed = threading.Event()  # set when the current flight arrives (or is cut short)

    while True:
        commands = []
        if flight is not None or fade_at is not None or marks_animating:
            # Moving or about to fade: wake every frame. time.sleep is precise
            # to about 1 ms on Windows in Python 3.11+; a queue timeout is not.
            time.sleep(FRAME_SECONDS)
        else:
            try:  # idle: sleep until a command comes, waking now and then to read window messages
                commands.append(_commands.get(timeout=0.25))
            except queue.Empty:
                pass
        while True:  # take everything queued, so a stop is never behind a stale point
            try:
                commands.append(_commands.get_nowait())
            except queue.Empty:
                break

        now = time.monotonic()
        for command in commands:
            # One try per command: if Windows refuses one (an OSError from a
            # drawing call), only that command is skipped. Before 2026-12-17
            # the error escaped this loop and killed the pointer thread, and
            # with it the cursor and the marks until Jarvis restarted
            # (AUDIT-2026-12-17 H4). Other errors are real bugs and still
            # end the thread loudly (the traceback goes to the log).
            try:
                if command[0] == "point":
                    _, x, y, label, done = command
                    landed.set()  # a flight still in the air is replaced: free whoever waits on it
                    landed = done
                    monitor, scale = _monitor_at(x, y)
                    probe, _ = render(label, scale)
                    flip_x, flip_y = label_side((x, y), probe.size, monitor)
                    image, tip = render(label, scale, flip_x, flip_y)
                    if not visible:  # appear at your mouse, then fly from there
                        mouse = wintypes.POINT()
                        _user32.GetCursorPos(ctypes.byref(mouse))
                        position, alpha, shown_at = (float(mouse.x), float(mouse.y)), 0.0, now
                    window.set_picture(image, tip, position, alpha)
                    if not visible:
                        window.show()
                        visible = True
                    flight = (position, (float(x), float(y)), now, flight_seconds(position, (x, y)))
                    fade_at = None
                elif command[0] == "release":
                    if visible and fade_at is None:
                        # Linger, then fade (unless still flying: then linger after landing).
                        land = flight[2] + flight[3] if flight else now
                        fade_at = max(now, land) + LINGER_SECONDS
                elif command[0] == "marks":
                    _, token, mark_list = command
                    # Each mark is drawn at the scale of the monitor it is on.
                    places = [_monitor_at(*mark.centre) for mark in mark_list]
                    image, origin = marks.render(mark_list, places)
                    marks_origin = (float(origin[0]), float(origin[1]))
                    if not marks_visible:
                        marks_shown_at = now
                    # New marks replace old ones at once; fade in only if none were showing.
                    start_alpha = 1.0 if marks_visible else 0.0
                    marks_window.set_picture(image, (0, 0), marks_origin, start_alpha)
                    marks_painted_alpha = start_alpha
                    marks_window.show()
                    if visible:
                        window.show()  # keep the cursor above the marks
                    marks_visible, marks_token, marks_fade_at = True, token, None
                elif command[0] == "unmark":
                    if command[1] == marks_token and marks_visible and marks_fade_at is None:
                        marks_fade_at = now
                elif command[0] == "hide":
                    window.hide()
                    visible, flight, fade_at, alpha = False, None, None, 0.0
                    landed.set()
                    marks_window.hide()
                    marks_visible, marks_fade_at = False, None
            except OSError as e:
                _glitches.report(f"{command[0]} skipped", e)
                # A click waits for the cursor to land (clicking.py); don't
                # leave it waiting for its full timeout on a point that failed.
                landed.set()

        # One try per frame, for the same reason: a refused frame is skipped
        # and the next one (a frame or a quarter second later) tries again.
        try:
            marks_animating = False
            if marks_visible:
                marks_alpha, marks_animating, gone = fade_level(now, marks_shown_at, marks_fade_at)
                if gone:
                    marks_window.hide()
                    marks_visible, marks_fade_at, marks_animating = False, None, False
                elif marks_alpha != marks_painted_alpha:
                    # Repaint only when the fade level changed: the marks window can
                    # be large, and a still picture needs no repainting.
                    marks_window.move(marks_origin, marks_alpha)
                    marks_painted_alpha = marks_alpha

            if visible:
                if flight is not None:
                    start, end, began, seconds = flight
                    t = (now - began) / seconds
                    position = curve(start, end, ease(t))
                    if t >= 1:
                        position, flight = end, None
                        landed.set()
                alpha = min(1.0, (now - shown_at) / FADE_IN_SECONDS)
                if fade_at is not None and now >= fade_at:
                    alpha = min(alpha, 1 - (now - fade_at) / FADE_OUT_SECONDS)
                    if alpha <= 0:
                        window.hide()
                        visible, fade_at, alpha = False, None, 0.0
                if visible:
                    window.move(position, alpha)
        except OSError as e:
            _glitches.report("frame skipped", e)
            landed.set()  # the cursor can't be seen landing anyway: don't hold up a click
        _pump_messages()


def _ensure_thread() -> None:
    """
    Start the pointer thread on first use (making its windows takes a few
    milliseconds), and again if it died.

    Windows' drawing refusals no longer kill the thread (see _run), so it
    dies only on a real bug, whose traceback is already in the log. Before
    2026-12-17 a dead thread made every later point and click fail with
    "restart Jarvis"; now the next point starts a fresh thread (its windows
    die with the old thread, so it makes new ones) and says so in the log.
    """
    global _thread
    with _start_lock:
        if _thread is not None and _thread.is_alive():
            return
        if _thread is None:
            stop.on_stop(hide)  # pressing stop removes the cursor and the marks at once (registered once)
        else:
            print("[pointer] the pointer thread had died (its error is earlier in the log); starting it again")
        _thread = threading.Thread(target=_run, daemon=True, name="pointer")
        _thread.start()


def point(x: int, y: int, label: str) -> threading.Event:
    """
    Fly the cursor's tip to screen pixel (x, y) with `label` beside it.
    Returns an event that is set when it lands, for actions that should
    happen only once you've seen where (wait on it with a timeout).
    """
    _ensure_thread()
    done = threading.Event()
    _commands.put(("point", int(x), int(y), label, done))
    return done


_mark_tokens = itertools.count(1)


def show_marks(mark_list: list[marks.Mark]) -> int:
    """
    Show these marks (replacing any already up). Returns a token: pass it to
    clear_marks, so a timer left over from earlier marks can't clear newer ones.
    """
    if not mark_list:
        raise ValueError("show_marks needs at least one mark")
    _ensure_thread()
    token = next(_mark_tokens)
    _commands.put(("marks", token, list(mark_list)))
    return token


def clear_marks(token: int) -> None:
    """Fade out the marks shown under `token` (nothing happens if newer marks replaced them)."""
    if _thread is not None:
        _commands.put(("unmark", token))


def release() -> None:
    """Jarvis finished answering: fade the cursor out a second from now."""
    if _thread is not None:
        _commands.put(("release",))


def hide() -> None:
    """Remove the cursor and any marks now (stop pressed)."""
    if _thread is not None:
        _commands.put(("hide",))
