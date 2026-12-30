"""
jarvis_cursor.py: turn YOUR mouse pointer the Jarvis accent colour while Jarvis is using
the mouse and keyboard, and back to normal the moment it stops.

Why: when Jarvis clicks or types, the real pointer jumps around and your own
mouse movement would stop it (voice/takeover.py). A pointer that changes
colour says "Jarvis has the controls, hands off" at the exact spot your eyes
already are, the same idea as a busy cursor.

How (Win32 through ctypes):
  - claim(): draws a tinted arrow (Pillow), makes it a real Windows cursor
    (CreateIconIndirect), and installs it as the system's normal arrow, text
    I-beam and link hand (SetSystemCursor), so it shows over every app.
  - claim() first keeps a copy of each of your current pointers
    (CopyIcon of LoadCursor), and release() puts those copies back with
    SetSystemCursor: about a millisecond. Nothing is changed on disk.
  - The full reset, SystemParametersInfo(SPI_SETCURSORS), reloads your
    whole cursor scheme from the registry. It is exact but takes about
    1.7 s (measured 2026-12-16), so it runs only once, in the background at
    startup (reset_after_crash), to undo a tinted pointer left by a crash.

Safety: release() runs on Stop (stop.on_stop), at the end of every request
(brain.ask's finally) and at exit (atexit), and reset_after_crash() at
startup (main.py), so even a crash mid-action leaves at most one tinted pointer
until Jarvis starts again. JARVIS_CURSOR_TINT=false turns all of this off.
"""

import atexit
import ctypes
import threading
from ctypes import wintypes

from PIL import Image, ImageDraw, ImageFilter

from jarvis import config, stop
from jarvis.voice import style

_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)


class _ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wintypes.BOOL), ("xHotspot", wintypes.DWORD), ("yHotspot", wintypes.DWORD),
                ("hbmMask", wintypes.HBITMAP), ("hbmColor", wintypes.HBITMAP)]


class _BITMAPV5HEADER(ctypes.Structure):
    _fields_ = [
        ("bV5Size", wintypes.DWORD), ("bV5Width", wintypes.LONG), ("bV5Height", wintypes.LONG),
        ("bV5Planes", wintypes.WORD), ("bV5BitCount", wintypes.WORD), ("bV5Compression", wintypes.DWORD),
        ("bV5SizeImage", wintypes.DWORD), ("bV5XPelsPerMeter", wintypes.LONG), ("bV5YPelsPerMeter", wintypes.LONG),
        ("bV5ClrUsed", wintypes.DWORD), ("bV5ClrImportant", wintypes.DWORD), ("bV5RedMask", wintypes.DWORD),
        ("bV5GreenMask", wintypes.DWORD), ("bV5BlueMask", wintypes.DWORD), ("bV5AlphaMask", wintypes.DWORD),
        ("bV5CSType", wintypes.DWORD), ("bV5Endpoints", ctypes.c_byte * 36), ("bV5GammaRed", wintypes.DWORD),
        ("bV5GammaGreen", wintypes.DWORD), ("bV5GammaBlue", wintypes.DWORD), ("bV5Intent", wintypes.DWORD),
        ("bV5ProfileData", wintypes.DWORD), ("bV5ProfileSize", wintypes.DWORD), ("bV5Reserved", wintypes.DWORD),
    ]


_u32.GetDC.argtypes = [wintypes.HWND]
_u32.GetDC.restype = wintypes.HDC
_u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_u32.CreateIconIndirect.argtypes = [ctypes.POINTER(_ICONINFO)]
_u32.CreateIconIndirect.restype = wintypes.HICON
_u32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
_u32.LoadCursorW.restype = wintypes.HICON
_u32.CopyIcon.argtypes = [wintypes.HICON]
_u32.CopyIcon.restype = wintypes.HICON
_u32.SetSystemCursor.argtypes = [wintypes.HICON, wintypes.DWORD]
_u32.SetSystemCursor.restype = wintypes.BOOL
_u32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
_u32.SystemParametersInfoW.restype = wintypes.BOOL
_u32.GetSystemMetrics.argtypes = [ctypes.c_int]
_g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                  wintypes.HANDLE, wintypes.DWORD]
_g32.CreateDIBSection.restype = wintypes.HBITMAP
_g32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT, ctypes.c_void_p]
_g32.CreateBitmap.restype = wintypes.HBITMAP
_g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]

# The system pointers that get the tinted arrow: the normal arrow, the text
# I-beam (shown over any text field) and the link hand. Swapping only the
# arrow would flip back to white over every text box Jarvis types into.
_OCR_NORMAL, _OCR_IBEAM, _OCR_HAND = 32512, 32513, 32649
_SPI_SETCURSORS = 0x0057
_SM_CXCURSOR = 13

# The classic arrow outline, in a 32-unit box with its tip at (0, 0) (the hotspot).
_ARROW = [(0, 0), (0, 22), (5.6, 17.2), (9.4, 25.6), (12.6, 24.2), (8.9, 16.0), (16.0, 16.0)]
_FILL = style.ACCENT
_OUTLINE = (255, 255, 255)  # a white edge, as Windows' own arrow has, so it holds its shape on dark pages

_lock = threading.Lock()
_claimed = False
_saved: dict[int, int] = {}  # pointer id -> a copy of your own pointer, to put back
_master = None  # the cursor handle we copy from (SetSystemCursor consumes the handle it's given)


def draw_arrow(size: int) -> Image.Image:
    """The accent arrow as a size x size RGBA image, with a white edge and a soft shadow."""
    k = 4  # drawn 4x larger and shrunk, for smooth edges
    scale = size * k / 32
    pad = 2.0 * scale  # room for the edge and shadow left of and above the tip
    points = [(pad + x * scale, pad + y * scale) for x, y in _ARROW]
    big = Image.new("RGBA", (size * k, size * k), (0, 0, 0, 0))
    shadow = Image.new("RGBA", big.size, (0, 0, 0, 0))  # for white pages, where the white edge vanishes
    ImageDraw.Draw(shadow).polygon([(x, y + 1.5 * scale) for x, y in points], fill=(0, 0, 0, 130))
    big.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(1.6 * scale)))
    d = ImageDraw.Draw(big)
    d.polygon(points, fill=_FILL + (255,), outline=_OUTLINE + (255,), width=max(1, round(1.6 * scale)))
    return big.resize((size, size), Image.Resampling.LANCZOS)


def hotspot(size: int) -> int:
    """Where the arrow's tip lands in the image (x and y are the same)."""
    return round(2.0 * size / 32)


def _make_cursor(size: int):
    """Turn the arrow image into a Windows cursor handle (HCURSOR)."""
    img = draw_arrow(size)
    header = _BITMAPV5HEADER(bV5Size=ctypes.sizeof(_BITMAPV5HEADER), bV5Width=size, bV5Height=-size,
                             bV5Planes=1, bV5BitCount=32, bV5Compression=3,  # BI_BITFIELDS
                             bV5RedMask=0x00FF0000, bV5GreenMask=0x0000FF00, bV5BlueMask=0x000000FF,
                             bV5AlphaMask=0xFF000000)
    screen = _u32.GetDC(None)
    bits = ctypes.c_void_p()
    colour = _g32.CreateDIBSection(screen, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
    _u32.ReleaseDC(None, screen)
    if not colour:
        raise ctypes.WinError(ctypes.get_last_error())
    r, g, b, a = img.split()
    bgra = Image.merge("RGBA", (b, g, r, a)).tobytes()  # Windows wants blue, green, red, alpha
    ctypes.memmove(bits, bgra, len(bgra))
    mask = _g32.CreateBitmap(size, size, 1, 1, None)  # all zero: the colour bitmap's alpha decides
    info = _ICONINFO(fIcon=False, xHotspot=hotspot(size), yHotspot=hotspot(size), hbmMask=mask, hbmColor=colour)
    cursor = _u32.CreateIconIndirect(ctypes.byref(info))
    _g32.DeleteObject(colour)  # the cursor keeps its own copies
    _g32.DeleteObject(mask)
    if not cursor:
        raise ctypes.WinError(ctypes.get_last_error())
    return cursor


def claim() -> None:
    """Jarvis is about to use the mouse or keyboard: turn the pointer tinted (no-op if it already is)."""
    global _claimed, _master
    if not config.CURSOR_TINT:
        return
    with _lock:
        if _claimed:
            return
        if _master is None:
            _master = _make_cursor(_u32.GetSystemMetrics(_SM_CXCURSOR) or 32)
        try:
            for which in (_OCR_NORMAL, _OCR_IBEAM, _OCR_HAND):
                # Keep a copy of your pointer first: LoadCursor gives the one in use now.
                mine = _u32.CopyIcon(_u32.LoadCursorW(None, ctypes.c_void_p(which)))
                if not mine:
                    raise ctypes.WinError(ctypes.get_last_error())
                _saved[which] = mine
                # SetSystemCursor takes ownership of (and later destroys) the
                # handle it is given, so each pointer gets its own copy of ours.
                if not _u32.SetSystemCursor(_u32.CopyIcon(_master), which):
                    raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            # Half done: say the arrow is already tinted but the I-beam failed.
            # _claimed is still False, so release() would do nothing and the
            # arrow would stay tinted until a restart (AUDIT-2026-12-17 M9).
            # Put back what was swapped, then report the error as before.
            _restore_saved()
            raise
        _claimed = True


def _restore_saved() -> None:
    """
    Put back every pointer in _saved, then forget them. Caller holds _lock.

    Every pointer is tried even if one fails: before 2026-12-17 the first
    failure stopped the loop and left the others tinted (AUDIT-2026-12-17 M9).
    If any fails, the full scheme reload (reset_after_crash, ~1.7 s in the
    background) puts the real pointers back from the registry. Without that,
    the next claim() would save the stuck tinted pointer as "yours".
    """
    failed = []
    for which, mine in _saved.items():
        if not _u32.SetSystemCursor(mine, which):  # takes ownership of our saved copy
            failed.append(f"{which}: {ctypes.WinError(ctypes.get_last_error())}")
    _saved.clear()
    if failed:
        print(f"[cursor] could not put back pointer(s) {'; '.join(failed)}; reloading the pointer scheme")
        reset_after_crash()


def release() -> None:
    """Jarvis is done with the controls: put your own pointers back (about 1 ms)."""
    global _claimed
    with _lock:
        if not _claimed:
            return
        # No exception from here: release() runs inside brain.ask's finally,
        # where a raise would replace the answer with an error over a pointer
        # colour. A failure is logged and repaired by _restore_saved instead.
        _restore_saved()
        _claimed = False


def reset_after_crash() -> None:
    """
    At startup, in the background: reload your cursor scheme from the
    registry (about 1.7 s), in case an earlier run crashed while the pointer
    was tinted. Harmless when it wasn't: you get the same pointers back.
    """
    def run() -> None:
        if not _u32.SystemParametersInfoW(_SPI_SETCURSORS, 0, None, 0):
            print(f"[cursor] could not reload the pointer scheme: {ctypes.WinError(ctypes.get_last_error())}")

    threading.Thread(target=run, daemon=True, name="cursor-reset").start()


stop.on_stop(release)
atexit.register(release)
