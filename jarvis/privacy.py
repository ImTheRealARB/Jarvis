"""
privacy.py: what must never reach the model provider or the log.

  hide(image, origin)     blacks out password manager windows in a screenshot.
                          EVERY picture that leaves the laptop goes through it
                          (look_at_screen, pointing by sight, the MCP server).
  is_private(hwnd)        is this window a password manager? Then uia.py does
                          not list what is on it, because that list is sent as
                          text with every request.
  call_for_log(...)       a tool call as the log shows it: what Jarvis typed
  question_for_log(...)   for you is replaced by its length.

Not covered: a password manager inside the browser (its popup or its website),
and secrets in ordinary windows (an API key in a text file, a shown password on
a web page). Finding those needs a model that looks at the picture; hide() is
the place for one.

Password boxes are not blacked out: they show dots, not the password. What
Jarvis TYPES into one is guarded in desktop.type_text, which asks you first.
"""

import ctypes
import json
import re
from ctypes import wintypes

import psutil
from PIL import Image

# Program files of password managers, and of Windows' own password prompt.
PRIVATE_PROGRAMS = frozenset({
    "1password.exe", "bitwarden.exe", "keepassxc.exe", "keepass.exe", "dashlane.exe", "lastpass.exe",
    "protonpass.exe", "proton pass.exe", "nordpass.exe", "enpass.exe", "roboform.exe", "keeperpasswordmanager.exe",
    "credentialuibroker.exe",
})

_user32 = ctypes.WinDLL("user32")  # own copies, so these signatures can't clash with other modules'
_dwm = ctypes.WinDLL("dwmapi")
_ENUM = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
_user32.EnumWindows.argtypes = [_ENUM, ctypes.c_void_p]
_user32.IsWindowVisible.argtypes = _user32.IsIconic.argtypes = [ctypes.c_void_p]
_user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
_user32.GetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_dwm.DwmGetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong]
_FRAME, _CLOAKED = 9, 14  # DwmGetWindowAttribute: the visible frame in real pixels; hidden by Windows itself
_SEE_THROUGH = 0x00080000 | 0x00000020  # WS_EX_LAYERED, WS_EX_TRANSPARENT


def is_private(hwnd: int) -> bool:
    """Is this a password manager's window? (well under a millisecond)"""
    pid = ctypes.c_ulong()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    try:
        return psutil.Process(pid.value).name().lower() in PRIVATE_PROGRAMS
    except psutil.NoSuchProcess:  # the program closed this very moment, its window with it
        return False


def _windows() -> list[tuple[int, tuple[int, int, int, int]]]:
    """(handle, box in screen pixels) of every window you can see, the front one first."""
    found = []

    def look(hwnd, _):
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True
        cloaked = ctypes.c_ulong()  # e.g. on another virtual desktop
        _dwm.DwmGetWindowAttribute(hwnd, _CLOAKED, ctypes.byref(cloaked), 4)
        box = wintypes.RECT()
        if cloaked.value or _dwm.DwmGetWindowAttribute(hwnd, _FRAME, ctypes.byref(box), ctypes.sizeof(box)):
            return True  # (a result other than 0 = this window has no frame)
        if box.right > box.left and box.bottom > box.top:
            found.append((hwnd, (box.left, box.top, box.right, box.bottom)))
        return True

    _user32.EnumWindows(_ENUM(look), None)  # Windows lists them from front to back
    return found


def _covers(hwnd: int) -> bool:
    """Does this window hide what is behind it, in a screenshot too? When unsure: no, so we black out too much."""
    affinity = ctypes.c_ulong()  # not 0 = the window is left out of screenshots (Jarvis's own dial)
    _user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity))
    return not affinity.value and not _user32.GetWindowLongW(hwnd, -20) & _SEE_THROUGH  # -20 = GWL_EXSTYLE


def hide(image: Image.Image, origin: tuple[int, int]) -> Image.Image:
    """
    The screenshot with every password manager window black. Give it the picture
    at full size; `origin` is the screen position of its top-left corner. An
    error here is not caught: a picture that can't be checked must not be sent.
    """
    windows = _windows()
    private = {hwnd for hwnd, _ in windows if is_private(hwnd)}
    if not private:
        return image
    # Painted from the back window to the front one, like the screen itself: a
    # manager marks its area, a window in front of it clears its own area again.
    mask = Image.new("1", image.size, 0)
    for hwnd, (left, top, right, bottom) in reversed(windows):
        if hwnd in private or _covers(hwnd):
            mask.paste(int(hwnd in private), (left - origin[0], top - origin[1], right - origin[0], bottom - origin[1]))
    hidden = image.convert("RGB")
    hidden.paste((0, 0, 0), (0, 0, *image.size), mask)
    print("[privacy] a password manager was blacked out in the screenshot")
    return hidden


# --- the log ----------------------------------------------------------------------
def call_for_log(name: str, arguments: str) -> str:
    """
    A tool's arguments as the log shows them. Text typed for you can be a
    password or a private message, so only its length is written down.
    """
    if name != "type_text":
        return arguments
    try:
        return json.dumps({"text": f"[{len(json.loads(arguments)['text'])} characters]"})
    except (ValueError, KeyError, TypeError):  # the model sent something broken: it may still hold the text
        return json.dumps({"text": f"[unreadable, {len(arguments)} characters]"})


def question_for_log(text: str) -> str:
    """The same for a question or reply that quotes it: 'Shall I type "..." into "Notepad"?' (approval.describe)"""
    return re.sub(r'\btype ".*" into "', 'type "[hidden]" into "', text, flags=re.S)
