"""
running.py: is Jarvis running, and has it finished starting?

The settings window is a separate program, so it can't look at Jarvis's
variables. Windows has "named objects" for this: one program creates one, any
other can look it up by name, and Windows removes it the moment the program
that made it ends, however it ends. So a crash can never leave a stale "yes"
behind, which a file on disk would.
"""

import ctypes
from ctypes import wintypes

MUTEX = "Local\\JarvisVoiceAssistant"  # made by main.py as it starts (it also keeps a second copy out)
_READY = "Local\\JarvisReady"          # made by main.py once you can talk to it
_SYNCHRONIZE = 0x00100000              # the smallest right that lets us look an object up

# Our own handle on kernel32: argument types set here can't clash with the ones
# other files set on the shared ctypes.windll.kernel32.
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenMutexW.argtypes = _k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenMutexW.restype = _k32.OpenEventW.restype = wintypes.HANDLE
_k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
_k32.CreateEventW.restype = wintypes.HANDLE
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL


def mark_ready() -> None:
    """Called by main.py when it is ready. Never closed: Windows does that when Jarvis ends."""
    if not _k32.CreateEventW(None, True, True, _READY):
        raise ctypes.WinError(ctypes.get_last_error())


def _exists(open_object, name: str) -> bool:
    handle = open_object(_SYNCHRONIZE, False, name)
    if not handle:
        return False
    _k32.CloseHandle(handle)
    return True


def status() -> str:
    """ "off", "starting" or "ready". """
    if not _exists(_k32.OpenMutexW, MUTEX):
        return "off"
    return "ready" if _exists(_k32.OpenEventW, _READY) else "starting"
