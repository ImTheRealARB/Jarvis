"""
glass.py: the material the capsule is made of.

The capsule is a piece of dark glass. What is behind it shows through, soft
and dimmed; near the rim the picture bends, the way a thick glass edge does.

Where the picture comes from: Jarvis's window is hidden from screen captures
(WDA_EXCLUDEFROMCAPTURE, set in indicator.py so Jarvis never sees itself). That
has a useful side effect. A capture of the area under the capsule shows exactly
what is BEHIND it. We take that, small, blur it, darken it, and draw it as the
capsule's body.

What keeps it cheap (measured 2026-12-30 on this laptop):
  * The capture is shrunk 3 to 6 times each way (step_for). Blurred glass has no
    fine detail, so nobody can tell, and there is 9 to 36 times less to work on.
  * A capture takes about 20 ms, nearly all of it waiting for the display, so it
    runs in its own thread (Backdrop) and the drawing never waits for it.
  * It only runs while a card is open, 12 times a second at most, and a picture
    that looks the same as the last one is thrown away: nothing is redrawn over
    a still page.

What keeps it readable: the glass is darkened more over bright pages than over
dark ones (see _DARKEST below), so white text always has at least about 9:1
contrast, and grey text 4.5:1. That is checked in tests/test_glass.py.

The picture stays in memory, a few hundred pixels wide. It is never saved,
logged or sent anywhere.

Solid instead of glass, on purpose: when Windows' own "Transparency effects"
switch is off, while the battery saver is on, or with JARVIS_GLASS=false.
"""

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from jarvis.voice import style
from jarvis.voice.glitches import GlitchLog

_SOFT = 4.0         # blur of the body, in glass pixels (one stands for 3 to 6 screen pixels, see step_for)
_CLEAR = 1.5        # blur at the rim: sharper, so you can see the page bend there, but no stray letters
_VIVID = 1.55       # colours are made stronger before darkening, or everything turns to grey mud
_BRIGHTEST = 0.21   # the brightest the body may get (0..1), over a white page
_DARKEST = 0.42     # at least this much ink is mixed in, also over a dark page
_PER_SECOND = 6     # new pictures a second while the page behind moves. It is so blurred that more can hardly be seen
_CHANGED = 1.2      # average difference (0..255) under which two captures count as the same picture

_glitches = GlitchLog("glass")


def step_for(k: float) -> int:
    """How many screen pixels one glass pixel stands for, across and down, at screen scale k (1.5 = 150%)."""
    return max(2, round(2.67 * k))


@dataclass(frozen=True)
class Pane:
    """One finished picture of what is behind the capsule, ready to be drawn as glass."""
    x: int                 # where its top-left corner is on the screen (screen pixels)
    y: int
    soft: Image.Image      # the body: blurred and darkened (RGB, one pixel per `step`)
    clear: Image.Image     # the rim: darkened, hardly blurred
    bright: float          # how bright the page behind is, 0..1 (the shadow and the rim's light use it)
    serial: int = field(default=0)  # goes up with every new picture, so the renderer knows to redraw


def make_pane(small: Image.Image, x: int, y: int, serial: int = 0) -> Pane:
    """Turn a small capture (RGB, one pixel per `step`) into glass."""
    soft = np.asarray(small.filter(ImageFilter.GaussianBlur(_SOFT)), np.float32) / 255
    clear = np.asarray(small.filter(ImageFilter.GaussianBlur(_CLEAR)), np.float32) / 255
    # How much ink each spot needs follows the soft picture's brightness, for
    # the rim too, so body and rim never differ in tone.
    light = soft @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ink = np.maximum(_DARKEST, 1 - _BRIGHTEST / np.maximum(light, 1e-3))[..., None]

    def tinted(picture: np.ndarray, ink: np.ndarray) -> Image.Image:
        grey = picture.mean(axis=2, keepdims=True)
        vivid = np.clip(grey + (picture - grey) * _VIVID, 0, 1)
        out = vivid * (1 - ink) + np.array(style.INK, np.float32) / 255 * ink
        return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")

    # The rim lets a little more light through: that is what makes an edge glint.
    return Pane(x, y, tinted(soft, ink), tinted(clear, ink * 0.86), float(light.mean()), serial)


def pane_from(picture: Image.Image, k: float, x: int = 0, y: int = 0) -> Pane:
    """Glass over a given picture: for the README screenshots and the tests, where there is no screen."""
    n = step_for(k)
    small = picture.convert("RGB").resize((-(-picture.width // n), -(-picture.height // n)), Image.Resampling.BOX)
    return make_pane(small, x, y, serial=1)


# --- the capture ---------------------------------------------------------------------
class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


# Our own library handles with every function declared (the project's ctypes rule).
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)
_u32.GetDC.argtypes, _u32.GetDC.restype = [wintypes.HWND], wintypes.HDC
_u32.ReleaseDC.argtypes, _u32.ReleaseDC.restype = [wintypes.HWND, wintypes.HDC], ctypes.c_int
_g32.CreateCompatibleDC.argtypes, _g32.CreateCompatibleDC.restype = [wintypes.HDC], wintypes.HDC
_g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                  wintypes.HANDLE, wintypes.DWORD]
_g32.CreateDIBSection.restype = wintypes.HBITMAP
_g32.SelectObject.argtypes, _g32.SelectObject.restype = [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ
_g32.SetStretchBltMode.argtypes, _g32.SetStretchBltMode.restype = [wintypes.HDC, ctypes.c_int], ctypes.c_int
_g32.StretchBlt.argtypes = [wintypes.HDC, *[ctypes.c_int] * 4, wintypes.HDC, *[ctypes.c_int] * 4, wintypes.DWORD]
_g32.StretchBlt.restype = wintypes.BOOL
_SRCCOPY, _HALFTONE = 0x00CC0020, 4  # HALFTONE averages the pixels it drops instead of picking one


class _Grabber:
    """Copies one area of the screen, shrunk, into a small bitmap that it keeps between calls."""

    def __init__(self, w: int, h: int, step: int) -> None:
        self.w, self.h, self.step = w, h, step  # w, h: of the small picture
        self._screen = _u32.GetDC(None)
        self._dc = _g32.CreateCompatibleDC(self._screen)
        header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
        self._bits = ctypes.c_void_p()
        bitmap = _g32.CreateDIBSection(self._screen, ctypes.byref(header), 0, ctypes.byref(self._bits), None, 0)
        if not bitmap:
            raise ctypes.WinError(ctypes.get_last_error())
        _g32.SelectObject(self._dc, bitmap)
        _g32.SetStretchBltMode(self._dc, _HALFTONE)

    def grab(self, x: int, y: int) -> Image.Image:
        if not _g32.StretchBlt(self._dc, 0, 0, self.w, self.h, self._screen, x, y, self.w * self.step, self.h * self.step, _SRCCOPY):
            raise ctypes.WinError(ctypes.get_last_error())
        raw = ctypes.string_at(self._bits, self.w * self.h * 4)
        return Image.frombuffer("RGB", (self.w, self.h), raw, "raw", "BGRX", 0, 1)


class _POWER(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte), ("BatteryLifePercent", ctypes.c_byte),
                ("SystemStatusFlag", ctypes.c_byte), ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetSystemPowerStatus.argtypes, _k32.GetSystemPowerStatus.restype = [ctypes.POINTER(_POWER)], wintypes.BOOL


def allowed() -> bool:
    """
    May the capsule be see-through now? It follows Windows' own switch
    (Settings > Personalisation > Colours > Transparency effects) and, like
    Windows' own glass, goes solid while the battery saver is on.
    """
    import winreg

    power = _POWER()
    if _k32.GetSystemPowerStatus(ctypes.byref(power)) and power.SystemStatusFlag == 1:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return bool(winreg.QueryValueEx(key, "EnableTransparency")[0])
    except FileNotFoundError:  # never touched: Windows' default is on
        return True


class Backdrop:
    """
    Keeps a fresh Pane of what is behind the window while someone wants one.

    The overlay thread calls look(x, y) every frame while a card is open and
    rest() when it closes; it never waits. `pane` is the newest picture, or
    None until the first one is in (about 25 ms after opening).
    """

    def __init__(self, w: int, h: int, k: float) -> None:
        """w, h: the window in screen pixels. k: the screen's scale."""
        self.step = step_for(k)
        self.size = (-(-w // self.step), -(-h // self.step))  # rounded up, so the window is always covered
        self.pane: Pane | None = None
        self._at = (0, 0)
        self._wanted = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="glass").start()

    def look(self, x: int, y: int) -> None:
        self._at = (x, y)
        self._wanted.set()

    def rest(self) -> None:
        """Nothing is open: stop capturing, and forget the picture (next time the page may be another one)."""
        self._wanted.clear()
        self.pane = None

    def _run(self) -> None:
        grabber: _Grabber | None = None
        serial, before, before_at, still = 0, None, None, 0
        while True:
            self._wanted.wait()
            started = time.monotonic()
            x, y = self._at
            try:
                grabber = grabber or _Grabber(*self.size, self.step)
                small = grabber.grab(x, y)
            except OSError as e:
                # The screen is locked or a permission prompt covers it. The
                # last picture stays up and the next try is a moment later.
                _glitches.report("no picture of the screen", e)
                time.sleep(0.5)
                continue
            now = np.asarray(small, np.int16)
            same = (self.pane is not None and before_at == (x, y) and before is not None
                    and np.abs(now - before).mean() < _CHANGED)
            if not same:
                serial += 1
                pane = make_pane(small, x, y, serial)
                before, before_at = now, (x, y)
                if self._wanted.is_set():  # closed in the meantime: don't bring the old page back
                    self.pane = pane
            # A page that stands still is looked at less and less often: glass
            # over a document costs next to nothing, glass over a video moves.
            still = min(still + 1, 6) if same else 0
            time.sleep(max(0.005, (1 + still * 0.5) / _PER_SECOND - (time.monotonic() - started)))
