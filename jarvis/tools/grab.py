"""
grab.py: a screenshot that doesn't freeze Jarvis while it is taken.

Pillow's ImageGrab copies the screen in one step that keeps Python's lock (the
"GIL": only one thread at a time can run Python code), so for ~110 ms on a
3420 x 2149 screen NOTHING else in Jarvis moved. That happened at every press
of the talk key and every Enter: the capsule stuttered just as it opened, and
a typed request waited for it (measured 2026-12-30: 140 to 200 ms each).

Here the copy is done through ctypes, which lets go of the lock during a
Windows call. Windows hands the colours over as blue, green, red; swapping
them takes time as well, so that waits until somebody looks at the picture
(true_colours). Most requests never do.
"""

import ctypes
from ctypes import wintypes

import numpy as np
from PIL import Image

# Our own library handles with every function declared (the project's ctypes rule).
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)
_u32.GetDC.argtypes, _u32.GetDC.restype = [wintypes.HWND], wintypes.HDC
_u32.ReleaseDC.argtypes, _u32.ReleaseDC.restype = [wintypes.HWND, wintypes.HDC], ctypes.c_int
_u32.GetSystemMetrics.argtypes, _u32.GetSystemMetrics.restype = [ctypes.c_int], ctypes.c_int
_u32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_g32.CreateCompatibleDC.argtypes, _g32.CreateCompatibleDC.restype = [wintypes.HDC], wintypes.HDC
_g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
_g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
_g32.SelectObject.argtypes, _g32.SelectObject.restype = [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ
_g32.DeleteObject.argtypes, _g32.DeleteObject.restype = [wintypes.HGDIOBJ], wintypes.BOOL
_g32.DeleteDC.argtypes, _g32.DeleteDC.restype = [wintypes.HDC], wintypes.BOOL
_g32.BitBlt.argtypes = [wintypes.HDC, *[ctypes.c_int] * 4, wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
_g32.BitBlt.restype = wintypes.BOOL


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


_g32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                           ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT]
_g32.GetDIBits.restype = ctypes.c_int
# CAPTUREBLT: also windows with see-through parts, like ImageGrab.
_SRCCOPY, _CAPTUREBLT = 0x00CC0020, 0x40000000


def desktop() -> Image.Image:
    """
    Every monitor, as one picture whose red and blue are still swapped: pass it
    (or a piece of it) through true_colours before anyone sees it. Black stays
    black either way, so privacy.hide works on it as it is.
    """
    # Real pixels, whatever the display's scale is (225% here): without this
    # Windows may answer in the smaller, scaled numbers and hand back a blurred
    # piece of the screen. Set back afterwards, since it belongs to the thread.
    previous = _u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per monitor, v2
    try:
        return _copy()
    finally:
        _u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def _copy() -> Image.Image:
    left, top, width, height = (_u32.GetSystemMetrics(n) for n in (76, 77, 78, 79))  # SM_X/Y/CX/CYVIRTUALSCREEN
    pixels = np.empty((height, width, 4), np.uint8)  # not zeroed first: every byte is about to be written
    header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=width, biHeight=-height,  # minus: top row first
                               biPlanes=1, biBitCount=32)
    screen = _u32.GetDC(None)
    if not screen:
        raise ctypes.WinError(ctypes.get_last_error())
    memory = bitmap = None
    try:
        memory = _g32.CreateCompatibleDC(screen)
        bitmap = _g32.CreateCompatibleBitmap(screen, width, height)
        if not memory or not bitmap:
            raise ctypes.WinError(ctypes.get_last_error())
        before = _g32.SelectObject(memory, bitmap)
        copied = _g32.BitBlt(memory, 0, 0, width, height, screen, left, top, _SRCCOPY | _CAPTUREBLT)
        error = ctypes.get_last_error()
        _g32.SelectObject(memory, before)  # GetDIBits wants the bitmap free
        if not copied:  # the screen is locked, or a permission prompt covers it
            raise ctypes.WinError(error)
        if _g32.GetDIBits(memory, bitmap, 0, height, pixels.ctypes.data, ctypes.byref(header), 0) != height:
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        if bitmap:
            _g32.DeleteObject(bitmap)
        if memory:
            _g32.DeleteDC(memory)
        _u32.ReleaseDC(None, screen)
    # RGBX, not RGBA: the fourth byte means nothing here, and as "alpha 0" it would make the picture vanish.
    return Image.frombuffer("RGBX", (width, height), pixels, "raw", "RGBX", 0, 1)


def true_colours(picture: Image.Image) -> Image.Image:
    """The picture with red and blue where they belong (mode RGB)."""
    blue, green, red = picture.split()[:3]  # [:3]: a picture privacy.hide painted on has no fourth
    return Image.merge("RGB", (red, green, blue))
