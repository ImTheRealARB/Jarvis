"""
takeover.py: you take the wheel. While Jarvis is working through an app for
you (clicking, typing, pressing keys), touching your own mouse or keyboard
stops it, so it never fights you for the computer.

The idea comes from OpenAI's Skydive (2026-12-14), which "always prioritizes
user inputs over agent inputs". In Jarvis it is narrower on purpose:
  - Armed only BETWEEN Jarvis's actions in one request (after a click, while
    the model decides the next step). That is when you would want control.
  - Paused while an action runs (about 50 ms each). A probe on 2026-12-16
    showed the cursor jump Jarvis makes for a real-mouse click (SetCursorPos)
    reaches the mouse hook WITHOUT Windows' "injected" flag, so during an
    action Jarvis's own moves could look like yours.
  - Disarmed as soon as Jarvis starts talking. Moving the mouse while it
    speaks the answer is normal and must not cut it off.
What counts as you: the mouse moving MOVE_PX away from where it was when the
watch was armed (a nudge of a few pixels doesn't count), a mouse button, or
a key. Events Windows marks as injected (sent by a program) never count.

How it watches: two low-level hooks (mouse and keyboard) on their own thread,
like guiding.mouse_clicks() and hotkey.py. The hook functions only test a
few numbers and return; stopping runs on another thread.
"""

import ctypes
import math
import threading
from ctypes import wintypes

from jarvis import stop

MOVE_PX = 30  # how far (real pixels) the mouse must travel from where it was to count as you
# The tools that drive your mouse and keyboard; brain.py arms the watch after each.
# draw_in_excalidraw counts too: it presses Ctrl+/, types and pastes by itself.
ACTING_TOOLS = frozenset({"click", "type_text", "press_keys", "draw_in_excalidraw", "browser_tabs"})


class Rule:
    """Pure logic, no Windows calls (tests drive it): does this input mean you took over?"""

    def __init__(self, origin: tuple[int, int]) -> None:
        self.origin = origin  # the mouse's position when the watch was armed

    def mouse_move(self, x: int, y: int, injected: bool) -> bool:
        return not injected and math.dist((x, y), self.origin) >= MOVE_PX

    @staticmethod
    def press(injected: bool) -> bool:
        """A mouse button or a key."""
        return not injected


# --- the Windows side ----------------------------------------------------------
_WH_KEYBOARD_LL, _WH_MOUSE_LL = 13, 14
_WM_QUIT = 0x0012
_WM_MOUSEMOVE = 0x0200
_BUTTON_DOWNS = {0x0201, 0x0204, 0x0207, 0x020B}  # left, right, middle, X button
_KEY_DOWNS = {0x0100, 0x0104}  # WM_KEYDOWN, WM_SYSKEYDOWN
_LLMHF_INJECTED, _LLKHF_INJECTED = 0x01, 0x10


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("pt", wintypes.POINT), ("mouseData", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


_HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
_user32.SetWindowsHookExW.restype = ctypes.c_void_p
_user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
_user32.CallNextHookEx.restype = ctypes.c_ssize_t
_user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
_user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE


class Guard:
    """
    One request's watch. brain.ask() calls arm() after each acting tool,
    pause() before the next one, and disarm() when Jarvis starts speaking or
    the request ends. Each arm() starts a fresh hook thread; pause/disarm end it.
    """

    def __init__(self) -> None:
        self._thread_id: int | None = None
        self._thread: threading.Thread | None = None  # the hook thread, so pause() can wait for it
        self._lock = threading.Lock()
        self.took_over = False

    def arm(self) -> None:
        with self._lock:
            if self._thread_id is not None or self.took_over:
                return
            home = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(home))
            rule = Rule((home.x, home.y))
            ready = threading.Event()
            state: dict = {}

            def fire(why: str) -> None:
                if self.took_over:
                    return
                self.took_over = True
                # Not from inside the hook: stop handlers can take a while,
                # and Windows drops a hook that is slow to return.
                threading.Thread(target=lambda: stop.stop_everything(f"you took over ({why})"),
                                 daemon=True, name="takeover-stop").start()

            def mouse(n_code, w_param, l_param):
                if n_code == 0 and not self.took_over:
                    info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                    injected = bool(info.flags & _LLMHF_INJECTED)
                    if w_param == _WM_MOUSEMOVE and rule.mouse_move(info.pt.x, info.pt.y, injected):
                        fire("mouse moved")
                    elif w_param in _BUTTON_DOWNS and rule.press(injected):
                        fire("mouse clicked")
                return _user32.CallNextHookEx(None, n_code, w_param, l_param)

            def keyboard(n_code, w_param, l_param):
                if n_code == 0 and not self.took_over and w_param in _KEY_DOWNS:
                    info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    if rule.press(bool(info.flags & _LLKHF_INJECTED)):
                        fire("key pressed")
                return _user32.CallNextHookEx(None, n_code, w_param, l_param)

            procs = (_HOOKPROC(mouse), _HOOKPROC(keyboard))  # kept referenced until the thread ends

            def run() -> None:
                msg = wintypes.MSG()
                _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # gives this thread a message queue
                state["id"] = _kernel32.GetCurrentThreadId()
                module = _kernel32.GetModuleHandleW(None)
                hooks = [_user32.SetWindowsHookExW(_WH_MOUSE_LL, procs[0], module, 0),
                         _user32.SetWindowsHookExW(_WH_KEYBOARD_LL, procs[1], module, 0)]
                state["ok"] = all(hooks)
                state["error"] = ctypes.get_last_error()
                ready.set()
                if state["ok"]:
                    # A hook only runs while its thread waits for messages; WM_QUIT ends the wait.
                    while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                        pass
                for handle in hooks:
                    if handle:
                        _user32.UnhookWindowsHookEx(handle)

            thread = threading.Thread(target=run, daemon=True, name="takeover-watch")
            thread.start()
            if not ready.wait(5) or not state.get("ok"):
                raise OSError(f"couldn't watch your mouse and keyboard (Windows error {state.get('error')})")
            self._thread_id, self._thread = state["id"], thread

    def pause(self) -> None:
        """
        End the watch (it can be armed again). Returns once the hooks are gone.

        WM_QUIT only ASKS the hook thread to end. Jarvis's next click moves the
        mouse at once, and a hook still alive for those few milliseconds would
        take that for you and stop Jarvis (AUDIT-2026-12-17 M7). join() waits
        for the thread to finish, which is when its hooks have been removed.
        """
        with self._lock:
            if self._thread_id is not None:
                _user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
                self._thread.join(0.5)  # normally about a millisecond
                if self._thread.is_alive():
                    print("[takeover] the mouse/keyboard watch did not end within 0.5 s")
                self._thread_id = self._thread = None

    disarm = pause  # the same thing; two names so brain.py reads as what it means
