"""
frame.py: the settings window's frame: no title bar, and see-through material.

Windows normally draws a title bar and a page lives below it. Here the page
reaches the top edge and draws its own small buttons there (window.html), so
sidebar and content are one surface, the way Mac apps look. Everything else
stays Windows' own: resizing at the edges, snapping, the shadow, the round
corners, the opening and minimising animations.

How: Windows asks every window "how much of you is frame?" (the message
WM_NCCALCSIZE). We let it answer as usual, and then take back only the title
bar's height. That is why this is not a "borderless window", which would lose
all of the things above.
"""

import ctypes
from ctypes import wintypes

# Our own handles, not ctypes.windll.*: signatures set on the shared ones apply
# to the whole process (the CLAUDE.md "ctypes rule").
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_comctl = ctypes.WinDLL("comctl32")
_dwm = ctypes.WinDLL("dwmapi")
_SUBCLASSPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t,
                                   ctypes.c_size_t, ctypes.c_size_t)
_comctl.SetWindowSubclass.argtypes = [ctypes.c_void_p, _SUBCLASSPROC, ctypes.c_size_t, ctypes.c_size_t]
_comctl.DefSubclassProc.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
_comctl.DefSubclassProc.restype = ctypes.c_ssize_t
_u32.IsZoomed.argtypes = _u32.IsIconic.argtypes = [ctypes.c_void_p]
_u32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_u32.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
_u32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
_dwm.DwmSetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
_dwm.DwmExtendFrameIntoClientArea.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

_WM_CLOSE, _WM_WINDOWPOSCHANGING, _WM_WINDOWPOSCHANGED = 0x10, 0x46, 0x47
_WM_NCCALCSIZE, _WM_NCLBUTTONDOWN, _WM_SYSCOMMAND = 0x83, 0xA1, 0x112
_DARK_MODE, _BACKDROP = 20, 38  # DwmSetWindowAttribute: DWM is the part of Windows that draws window frames
_ACRYLIC = 3                    # the blurred, see-through material of the Start menu


class _WINDOWPOS(ctypes.Structure):
    _fields_ = [("hwnd", ctypes.c_void_p), ("after", ctypes.c_void_p), ("x", ctypes.c_int), ("y", ctypes.c_int),
                ("cx", ctypes.c_int), ("cy", ctypes.c_int), ("flags", ctypes.c_uint)]


# was_normal: neither maximised nor minimised a moment ago. hold: the place the window must keep right now.
_now: dict = {"was_normal": True, "hold": None}


@_SUBCLASSPROC
def _messages(hwnd, message, wparam, lparam, _id, _data):
    """Sees every message to the window before the window does."""
    if message == _WM_NCCALCSIZE and wparam:
        # lparam points at the window's outer rectangle; the answer is written into it.
        rect = ctypes.cast(lparam, ctypes.POINTER(wintypes.RECT))[0]
        top = rect.top
        _comctl.DefSubclassProc(hwnd, message, wparam, lparam)
        # A maximised window reaches past the screen by the width of its
        # border (33: the border, 92: its padding), so there we start below that.
        rect.top = top + (_u32.GetSystemMetrics(33) + _u32.GetSystemMetrics(92) if _u32.IsZoomed(hwnd) else 0)
        return 0
    if message == _WM_WINDOWPOSCHANGING and _now["hold"]:
        place = ctypes.cast(lparam, ctypes.POINTER(_WINDOWPOS))[0]
        place.x, place.y, place.cx, place.cy = _now["hold"]
    if message == _WM_WINDOWPOSCHANGED:
        normal = not (_u32.IsZoomed(hwnd) or _u32.IsIconic(hwnd))
        if normal and not _now["was_normal"]:
            # Back from maximised or minimised, and Windows has put it where it
            # was. WinForms, the toolkit under pywebview, now does the same
            # from its own notes, and adds the title bar we don't have: the
            # window grew by 31 px each time. So its place is held meanwhile.
            r = wintypes.RECT()
            _u32.GetWindowRect(hwnd, ctypes.byref(r))
            _now.update(was_normal=True, hold=(r.left, r.top, r.right - r.left, r.bottom - r.top))
            try:
                return _comctl.DefSubclassProc(hwnd, message, wparam, lparam)
            finally:
                _now["hold"] = None
        _now["was_normal"] = normal
    return _comctl.DefSubclassProc(hwnd, message, wparam, lparam)


def _set(hwnd: int, attribute: int, value: int) -> bool:
    number = ctypes.c_int(value)
    return _dwm.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(number), ctypes.sizeof(number)) == 0


def apply(form, dark: bool) -> bool:
    """
    Give a pywebview window (its WinForms form) this frame, before it shows.
    Returns whether Windows can draw the see-through material (Windows 11);
    where it can't, the page paints a plain sidebar.
    """
    from System.Drawing import Color  # .NET, which pywebview has loaded by now

    hwnd = form.Handle.ToInt64()
    _set(hwnd, _DARK_MODE, int(dark))
    glass = _set(hwnd, _BACKDROP, _ACRYLIC)
    if glass:
        form.BackColor = Color.Black  # black is "let the material through" once the frame covers the whole window:
        everywhere = (ctypes.c_int * 4)(-1, -1, -1, -1)
        _dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(everywhere))
    if not _comctl.SetWindowSubclass(hwnd, _messages, 1, 0):
        raise OSError("Windows refused the settings window's own frame")
    # Same place, same size, but work the frame out again (0x20), now that we answer.
    _u32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x01 | 0x02 | 0x04 | 0x10 | 0x20)

    def browser_ready(sender, _args) -> None:
        # Lets the page say which parts drag the window (CSS "app-region").
        sender.CoreWebView2.Settings.IsNonClientRegionSupportEnabled = True

    form.webview.CoreWebView2InitializationCompleted += browser_ready
    return glass


def set_dark(hwnd: int, dark: bool) -> None:
    _set(hwnd, _DARK_MODE, int(dark))


def press(hwnd: int, button: str) -> None:
    """What the page's window buttons do. Posted, so Windows does it in the window's own thread, with its animations."""
    if button == "close":
        _u32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)
    elif button == "minimise":
        _u32.PostMessageW(hwnd, _WM_SYSCOMMAND, 0xF020, 0)
    elif button == "maximise":
        _u32.PostMessageW(hwnd, _WM_SYSCOMMAND, 0xF120 if _u32.IsZoomed(hwnd) else 0xF030, 0)
    elif button == "upper edge":  # held down: Windows takes over and resizes until you let go (12 = the top border)
        _u32.PostMessageW(hwnd, _WM_NCLBUTTONDOWN, 12, 0)
    else:
        raise ValueError(f"no such window button: {button}")
