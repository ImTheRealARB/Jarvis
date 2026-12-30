"""
app_icons.py: the real icon of each app, for the rows of the command bar.

Where they come from: Windows keeps every Start-menu app in a hidden folder
(shell:AppsFolder), and gives out the picture of anything in a folder through
IShellItemImageFactory, the same way File Explorer gets its thumbnails. That
works for normal programs and Store apps alike; reading icons out of .exe files
would miss the Store apps.

When: in the background, after the app list has loaded (main.py). Windows took
26 s for 362 icons (2026-12-31), so they are kept in data/app_icons.npz and
later starts only read that file; just new apps are asked for. Once a week all
of them are fetched again, because an update can bring a new icon.
The display only ever looks in a dictionary (get()): it draws up to 60 frames a
second and must never wait for Windows. An app whose icon isn't there yet keeps
the plain grey sign.

Raw ctypes instead of comtypes: three calls don't justify the ~100 ms and the
generated files comtypes brings along.
"""

import ctypes
import functools
import json
import os
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import Image

FILE = Path(__file__).resolve().parent.parent.parent / "data" / "app_icons.npz"  # gitignored: it lists your apps
_KEEP_SECONDS = 7 * 24 * 3600

SIZE = 64  # fetched once at this size (sharp up to 300% scaling), then shrunk to what is drawn
_icons: dict[str, Image.Image] = {}  # lower-case app name -> its picture. Only ever added to: safe to read from any thread.

# Our own handles (the CLAUDE.md "ctypes rule"): signatures set on the shared
# ctypes.windll objects would change them for every other module.
_shell = ctypes.WinDLL("shell32", use_last_error=True)
_ole = ctypes.WinDLL("ole32", use_last_error=True)
_gdi = ctypes.WinDLL("gdi32", use_last_error=True)


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


class _BITMAP(ctypes.Structure):
    _fields_ = [("bmType", wintypes.LONG), ("bmWidth", wintypes.LONG), ("bmHeight", wintypes.LONG),
                ("bmWidthBytes", wintypes.LONG), ("bmPlanes", wintypes.WORD), ("bmBitsPixel", wintypes.WORD),
                ("bmBits", ctypes.c_void_p)]


class _HEADER(ctypes.Structure):  # BITMAPINFOHEADER
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


# IShellItemImageFactory's id: {bcc18b79-ba16-442f-80c4-8a59c30c463b}
_FACTORY = _GUID(0xBCC18B79, 0xBA16, 0x442F, (ctypes.c_ubyte * 8)(0x80, 0xC4, 0x8A, 0x59, 0xC3, 0x0C, 0x46, 0x3B))
_ICON_ONLY = 0x4  # SIIGBF_ICONONLY: the app's icon, never a preview of its contents

_shell.SHCreateItemFromParsingName.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(_GUID),
                                               ctypes.POINTER(ctypes.c_void_p)]
_shell.SHCreateItemFromParsingName.restype = ctypes.c_long
_ole.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
_ole.CoInitializeEx.restype = ctypes.c_long
_gdi.GetObjectW.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p]
_gdi.GetDIBits.argtypes = [wintypes.HDC, wintypes.HANDLE, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                           ctypes.c_void_p, wintypes.UINT]
_gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi.CreateCompatibleDC.restype = wintypes.HDC
_gdi.DeleteDC.argtypes = [wintypes.HDC]
_gdi.DeleteObject.argtypes = [wintypes.HANDLE]


def _method(this: ctypes.c_void_p, index: int, *argtypes):
    """Method number `index` of a COM object: its first field points at a table of function addresses."""
    table = ctypes.cast(this, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])


def _image(bitmap: int) -> Image.Image:
    """A Windows bitmap as a see-through PIL picture."""
    info = _BITMAP()
    if not _gdi.GetObjectW(bitmap, ctypes.sizeof(info), ctypes.byref(info)):
        raise OSError("Windows gave a bitmap that can't be read")
    w, h = info.bmWidth, abs(info.bmHeight)
    # A negative height asks for the rows from top to bottom (bitmaps are normally stored upside down).
    header = _HEADER(biSize=ctypes.sizeof(_HEADER), biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
    pixels = ctypes.create_string_buffer(w * h * 4)
    dc = _gdi.CreateCompatibleDC(None)
    try:
        if _gdi.GetDIBits(dc, bitmap, 0, h, pixels, ctypes.byref(header), 0) != h:
            raise OSError("Windows didn't hand over the icon's pixels")
    finally:
        _gdi.DeleteDC(dc)
    # "BGRa": blue first, and the colours already multiplied by how solid the
    # pixel is. PIL turns that into ordinary RGBA, or edges would look dirty.
    return Image.frombuffer("RGBA", (w, h), pixels.raw, "raw", "BGRa", 0, 1).copy()


def fetch(app_id: str, size: int = SIZE) -> Image.Image:
    """The icon of one Start-menu app. Needs a thread where CoInitializeEx was called. Raises OSError."""
    factory = ctypes.c_void_p()
    failed = _shell.SHCreateItemFromParsingName("shell:AppsFolder\\" + app_id, None, ctypes.byref(_FACTORY),
                                                ctypes.byref(factory))
    if failed < 0:
        raise OSError(f"no such app for Windows (0x{failed & 0xFFFFFFFF:08x})")
    try:
        bitmap = wintypes.HANDLE()
        # GetImage is the first method after the three every COM object has.
        failed = _method(factory, 3, wintypes.SIZE, ctypes.c_int, ctypes.POINTER(wintypes.HANDLE))(
            factory, wintypes.SIZE(size, size), _ICON_ONLY, ctypes.byref(bitmap))
        if failed < 0:
            raise OSError(f"no icon (0x{failed & 0xFFFFFFFF:08x})")
        try:
            return _image(bitmap)
        finally:
            _gdi.DeleteObject(bitmap)
    finally:
        _method(factory, 2)(factory)  # Release: tell Windows we are done with it


def _saved() -> tuple[dict[str, Image.Image], bool]:
    """The icons kept on disk, {Windows' id: picture}, and whether they are due to be fetched again."""
    try:
        old = time.time() - FILE.stat().st_mtime > _KEEP_SECONDS
        with np.load(FILE, allow_pickle=False) as kept:
            pictures = kept["pixels"]
            return {app_id: Image.fromarray(p) for app_id, p in zip(json.loads(str(kept["ids"])), pictures)}, old
    except FileNotFoundError:
        return {}, True
    except Exception as e:  # a half-written or damaged file: it is only a copy, so say so and fetch them again
        print(f"[icons] {FILE.name} can't be read, fetching the icons again: {type(e).__name__}: {e}")
        return {}, True


def _save(icons: dict[str, Image.Image]) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    with open(tmp, "wb") as f:  # an open file, or numpy would add ".npz" to the name
        np.savez_compressed(f, ids=np.array(json.dumps(list(icons))), pixels=np.stack([np.asarray(i) for i in icons.values()]))
    os.replace(tmp, FILE)  # in one go: a crash halfway leaves the old file


def load(apps: dict[str, str]) -> None:
    """Get the icons of these apps, {lower-case name: Windows' id}. Can be slow: only from a background thread."""
    started, missing = time.monotonic(), 0
    kept, old = _saved()
    # Old ones are shown all the same while the new ones come in.
    fresh = {name: app_id for name, app_id in apps.items() if old or app_id not in kept}
    _icons.update({name: kept[app_id] for name, app_id in apps.items() if app_id in kept})
    if fresh:
        failed = _ole.CoInitializeEx(None, 2)  # 2 = COINIT_APARTMENTTHREADED, which the shell's objects want
        if failed < 0:
            raise OSError(f"Windows' COM didn't start on this thread (0x{failed & 0xFFFFFFFF:08x})")
        try:
            for name, app_id in fresh.items():
                try:
                    picture = fetch(app_id)
                    if picture.size != (SIZE, SIZE):
                        picture = picture.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
                    _icons[name] = kept[app_id] = picture
                except OSError:
                    missing += 1  # a leftover Start-menu entry of a removed app: it keeps the grey sign
                time.sleep(0.002)  # let others run: nobody is waiting for this
        finally:
            _ole.CoUninitialize()
        if len(fresh) > missing:
            _save(kept)
    print(f"[icons] {len(apps) - missing} app icons in {time.monotonic() - started:.1f} s ({len(fresh)} from Windows)"
          + (f", {missing} without one" if missing else ""))


@functools.lru_cache(maxsize=64)
def _resized(picture_id: int, name: str, size: int) -> Image.Image:
    return _icons[name].resize((size, size), Image.Resampling.LANCZOS)


def get(name: str, size: int) -> Image.Image | None:
    """This app's icon at size x size pixels, or None while (or if) there is none. Never waits."""
    name = name.lower()
    picture = _icons.get(name)
    # id() in the key: should an app's picture ever be replaced, the old small copy isn't used again.
    return None if picture is None else _resized(id(picture), name, size)
