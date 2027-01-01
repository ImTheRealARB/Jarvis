"""
admin.py: how Jarvis works on programs that run as administrator.

The problem (2027-01-01): "open WizTree and run a scan" failed. WizTree runs as
administrator, Jarvis doesn't, and Windows lets no ordinary program click or type
into an administrator's window (the rule is called UIPI). Key presses were the
worst: Windows drops them and still reports success.

The answer is a small helper (admin_helper.py) that does run as administrator.
Jarvis itself stays an ordinary program:
  - Every app Jarvis opens would otherwise run as administrator too, and so would
    Brave, and every Claude Code job.
  - Jarvis's code sits in your Documents. If Windows started it as administrator by
    itself at every login, any program on your account could edit that code and get
    administrator rights without you ever being asked.
So Windows asks YOU (the "Do you want to allow this app" box), the first time
Jarvis needs it. One yes lasts until Jarvis quits.

How the two talk: Jarvis opens a named pipe (a private line between two programs)
with a random name and key, and the helper it just started connects to it. The
helper never listens for anybody, so no other program can give it orders. When
Jarvis ends, the line breaks and the helper ends too.

This file must stay cheap to import: uia.py needs it at startup.
"""

import ctypes
import json
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

HELPER = Path(__file__).resolve().with_name("admin_helper.py")

_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copies: see CLAUDE.md, "ctypes rule"
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
_user32.GetForegroundWindow.restype = ctypes.c_void_p
_user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
_user32.WindowFromPoint.argtypes = [wintypes.POINT]
_user32.WindowFromPoint.restype = ctypes.c_void_p
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
_advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.POINTER(wintypes.DWORD)]


class NotAllowed(RuntimeError):
    """You said no to Windows' question (or it timed out). The message is for the model."""


# --- who runs as administrator ------------------------------------------------------
def _token_elevated(process) -> bool | None:
    """Is this process running as administrator? None = Windows won't say."""
    token = wintypes.HANDLE()
    if not _advapi32.OpenProcessToken(process, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
        return None
    try:
        value, size = wintypes.DWORD(), wintypes.DWORD()
        if not _advapi32.GetTokenInformation(token, 20, ctypes.byref(value), 4, ctypes.byref(size)):  # TokenElevation
            return None
        return bool(value.value)
    finally:
        _kernel32.CloseHandle(token)


_we_are = bool(_token_elevated(_kernel32.GetCurrentProcess()))


def above_us(hwnd) -> bool:
    """Does this window's program have more rights than we do, so that our clicks and keys bounce off? (~10 us)"""
    if _we_are or not hwnd:
        return False
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process = _kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return ctypes.get_last_error() == 5  # "access denied" = above us; anything else = it just closed
    try:
        return _token_elevated(process) is not False
    finally:
        _kernel32.CloseHandle(process)


def front_is_above() -> bool:
    return above_us(_user32.GetForegroundWindow())


def _spot_is_above(x: int, y: int) -> bool:
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # (x, y) are real pixels
    try:
        return above_us(_user32.WindowFromPoint(wintypes.POINT(x, y)))
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


# --- the helper ----------------------------------------------------------------------
class _SHELLEXECUTEINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG), ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]


_line = None  # the open connection to the helper, or None
_line_lock = threading.Lock()  # one question at a time on the line
_start_lock = threading.Lock()  # and one Windows question at a time


def ready() -> bool:
    """Is the helper there already? (so nothing would be asked)"""
    return _line is not None


def _launch(arguments: str, verb: str):
    """Start the helper through Windows' shell ("runas" = ask for administrator). Returns its process handle."""
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(_SHELLEXECUTEINFO)]
    info = _SHELLEXECUTEINFO(cbSize=ctypes.sizeof(_SHELLEXECUTEINFO), fMask=0x40,  # SEE_MASK_NOCLOSEPROCESS
                             hwnd=_user32.GetForegroundWindow(),  # so the question comes up in front, not in the taskbar
                             lpVerb=verb, lpFile=sys.executable, lpParameters=arguments,
                             lpDirectory=str(HELPER.parent.parent), nShow=0)
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        error = ctypes.get_last_error()
        if error == 1223:  # ERROR_CANCELLED: you clicked No, or let it time out
            raise NotAllowed("Windows asked the user to allow administrator access and the answer was no, so nothing "
                             "was done. Tell the user in a few words; don't ask Windows again in this request.")
        raise ctypes.WinError(error)
    return info.hProcess


def ensure(verb: str = "runas") -> None:
    """
    Make sure the helper is there. The first time, Windows asks you; this waits
    for your answer. Raises NotAllowed on a no. (verb: tests pass "open", which
    starts the same helper without administrator rights and without a question.)
    """
    global _line
    if _line is not None:
        return
    with _start_lock:
        if _line is not None:
            return
        # Imported here: most sessions never need them, and startup time counts.
        import secrets
        from multiprocessing.connection import Listener

        name, key = rf"\\.\pipe\jarvis-admin-{secrets.token_hex(16)}", secrets.token_bytes(32)
        # The key goes on the helper's command line: Windows doesn't let an
        # ordinary program read the command line of an administrator's one.
        with Listener(name, family="AF_PIPE", authkey=key) as listener:
            print("[admin] asking Windows for administrator access")
            process = _launch(f'"{HELPER}" {name} {key.hex()}', verb)
            found: list = []
            waiting = threading.Thread(target=lambda: found.append(listener.accept()), daemon=True, name="admin-connect")
            waiting.start()
            deadline = time.monotonic() + 20  # you already said yes: this is only Python starting
            while waiting.is_alive() and time.monotonic() < deadline:
                waiting.join(0.1)
                if waiting.is_alive() and _kernel32.WaitForSingleObject(process, 0) == 0:
                    break  # it ended without connecting
            _kernel32.CloseHandle(process)
        if not found:
            raise RuntimeError("The administrator helper started but never answered (see data/admin.log).")
        _line = found[0]
        print("[admin] the helper is running as administrator" if ask("hello")["elevated"]
              else "[admin] the helper is running WITHOUT administrator rights")


def ask(what: str, **inputs):
    """Have the helper do one thing (the functions in admin_helper.DOES) and return its answer."""
    global _line
    with _line_lock:
        if _line is None:
            raise RuntimeError("the administrator helper is not running")
        try:
            _line.send_bytes(json.dumps([what, inputs]).encode())
            if not _line.poll(15):
                raise EOFError("no answer for 15 s")
            answer = json.loads(_line.recv_bytes())
        except (OSError, EOFError) as e:
            # A late answer would be taken for the next question's, so the line is closed for good.
            _line.close()
            _line = None
            raise RuntimeError(f"The administrator helper went away ({e}). Trying again will ask Windows again.") from e
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer["ok"]


def close() -> None:
    """End the helper (Jarvis quitting does the same)."""
    global _line
    with _line_lock:
        if _line is not None:
            _line.close()
            _line = None


# --- what the tools call ---------------------------------------------------------------
def allow_front() -> None:
    """Before acting on the window in front: if it runs as administrator, have the helper there (may ask you)."""
    if front_is_above():
        ensure()


def sends_for(x: int | None = None, y: int | None = None) -> bool:
    """Must the helper send this click or key press? (Windows drops ours if an administrator's window is in front or under it.)"""
    return front_is_above() or (x is not None and _spot_is_above(x, y))
