"""
hotkey.py: push-to-talk. Hold a key to talk to Jarvis, let go to send.

Two keys (2026-12-16), like OpenAI's Skydive:
  - the talk key (JARVIS_HOTKEY, Right Alt): hold it and speak (below).
  - the type key (JARVIS_TYPE_HOTKEY, Right Ctrl): TAP it and the overlay's
    typing box opens. Only a clean tap counts: if another key goes down
    while it is held (Right Ctrl + C), it was a shortcut and nothing opens.
Either way the answer is text, unless spoken replies are switched on in
Settings (JARVIS_VOICE_REPLIES).

How the key behaves (the "state machine" below decides this):
  - HOLD the key and talk, RELEASE it: Jarvis answers what you said.
  - DOUBLE-TAP it: Jarvis keeps listening (hands free) until you tap again,
    for long requests where holding a key is awkward.
  - A single short TAP while idle: nothing (the half-second of audio is dropped).
  - TAP it while Jarvis is thinking or talking: Stop, like the tray icon.
  - Press ANOTHER key while holding it (Right Ctrl + C, say): that was a
    shortcut, not a request, so the recording is thrown away.
  - Press ESC TWICE (within half a second) while Jarvis is thinking or
    talking: Stop as well (2026-12-16, the same gesture as OpenAI's Skydive).
    Esc still reaches your app: one Esc closes a menu as usual.

How it sees the key: a Windows "low-level keyboard hook" (WH_KEYBOARD_LL).
A normal registered hotkey (RegisterHotKey) only reports "pressed"; we also
need "released", and only a hook sees that. Two rules for hooks:
  1. The hook function must return fast. Windows silently removes a hook that
     takes too long (about 1 s), so it only writes (down/up, time) on a queue.
     A worker thread reads the queue and runs the state machine.
  2. The hook never swallows keys: every key still reaches your apps, so
     AltGr and every shortcut keep working.

Why we send an invisible extra key when you press Alt: pressing and releasing
Alt on its own tells the app in front to select its menu bar (try it in
Notepad). Sending an unassigned key code (0xE8) while Alt is down makes
Windows treat the press as a combination, so the menu bar stays put.
AutoHotkey uses the same trick ("menu mask key").
"""

import ctypes
import queue
import threading
import time
import traceback
from ctypes import wintypes

from jarvis import stop

# A press shorter than this is a "tap", not a "hold".
TAP_MAX_SECONDS = 0.30
# After a tap, a second press within this time makes a double-tap.
DOUBLE_TAP_GAP_SECONDS = 0.35
# The type key opens the typing box only if let go within this time.
TAP_TO_TYPE_SECONDS = 0.45  # held longer than this: dictation starts (TapWatch)
# Two Esc presses this close together stop Jarvis (while it is busy).
ESC_DOUBLE_SECONDS = 0.5
_VK_ESCAPE = 0x1B

# Names you can put in JARVIS_HOTKEY -> Windows virtual-key codes.
# Only single keys: a held combination like ctrl+space is awkward to hold.
_KEYS = {
    "right_alt": 0xA5,
    "left_alt": 0xA4,
    "right_ctrl": 0xA3,
    "right_shift": 0xA1,
    "caps_lock": 0x14,
    "scroll_lock": 0x91,
    "pause": 0x13,
    "insert": 0x2D,
    "menu": 0x5D,  # the "context menu" key, next to Right Ctrl on many keyboards
    **{f"f{n}": 0x70 + n - 1 for n in range(1, 25)},  # f1..f24 (0x70..0x87)
}
_ALT_KEYS = {0xA4, 0xA5}


def key_label(name: str) -> str:
    """How a key setting is written on screen: "right_alt" is "Right Alt", "" stays ""."""
    return name.strip().replace("_", " ").title()


def key_code(name: str) -> int:
    """Turn a JARVIS_HOTKEY name into a key code, or stop with a clear message."""
    code = _KEYS.get(name.strip().lower())
    if code is None:
        raise SystemExit(
            f"Unknown JARVIS_HOTKEY '{name}'. Use one of: {', '.join(sorted(_KEYS))}."
        )
    return code


class KeyMachine:
    """
    Turns key presses and releases into what Jarvis should do. Pure logic:
    no Windows calls, so tests can drive it with made-up times.

    Every method returns a list of events (usually zero or one):
      "start"  start recording (key went down while Jarvis was idle)
      "send"   stop recording and answer it
      "cancel" stop recording and throw it away (a lone short tap)
      "lock"   keep recording after the key is let go (double-tap)
      "stop"   halt Jarvis (key pressed while Jarvis was busy)
    """

    def __init__(self, is_busy) -> None:
        self._is_busy = is_busy  # function: True while Jarvis thinks or talks
        self.state = "idle"
        self._pressed_at = 0.0
        self._released_at = 0.0

    def reset(self) -> None:
        self.state = "idle"

    def down(self, now: float) -> list[str]:
        if self.state == "idle":
            if self._is_busy():
                self.state = "ignore_up"  # this press was a Stop; its release means nothing
                return ["stop"]
            self.state, self._pressed_at = "holding", now
            return ["start"]
        if self.state == "tap_wait":  # second press soon after a tap: double-tap
            self.state = "locked_down"
            return ["lock"]
        if self.state == "locked":  # a tap while hands-free: send it
            self.state = "ignore_up"
            return ["send"]
        return []  # holding / locked_down / ignore_up: key auto-repeat while held

    def other_key(self) -> list[str]:
        """
        A different key went down. While the talk key is held (not hands-free,
        where you may well type), that makes it a shortcut such as Right Ctrl+C:
        drop the recording, and let the talk key's release mean nothing.
        """
        if self.state == "holding":
            self.state = "ignore_up"
            return ["cancel"]
        return []

    def up(self, now: float) -> list[str]:
        if self.state == "holding":
            if now - self._pressed_at >= TAP_MAX_SECONDS:
                self.state = "idle"
                return ["send"]
            # A short tap: maybe the first half of a double-tap. Keep recording
            # until poll() decides (a cancel then costs nothing).
            self.state, self._released_at = "tap_wait", now
            return []
        if self.state == "locked_down":
            self.state = "locked"
        elif self.state == "ignore_up":
            self.state = "idle"
        return []

    def poll(self, now: float) -> list[str]:
        """Called often (every 50 ms): ends a lone tap once no second press came."""
        if self.state == "tap_wait" and now - self._released_at > DOUBLE_TAP_GAP_SECONDS:
            self.state = "idle"
            return ["cancel"]
        return []


class TapWatch:
    """
    The type key, while Jarvis is idle. Pure logic, like KeyMachine.
      a clean tap (no other key pressed while it was down, let go within
      TAP_TO_TYPE_SECONDS): open the typing box.
      held longer (only with `dictation` on): what you say is typed into the
      window you are in. poll() returns "dictate" when that starts, released()
      "send" when you let go, and another key pressed meanwhile means it was a
      shortcut after all: "cancel".
    """

    def __init__(self, is_busy, dictation: bool = False) -> None:
        self._is_busy = is_busy
        self._dictation = dictation
        self._down_at: float | None = None  # None: not held, or spoiled by another key
        self._dictating = False

    def down(self, now: float) -> None:
        if self._down_at is None:
            self._down_at = now
        # else: Windows repeating the key-down while it is held

    def poll(self, now: float) -> list[str]:
        """Call often: time passing is what turns a press into a hold."""
        if (not self._dictation or self._dictating or self._down_at is None
                or now - self._down_at <= TAP_TO_TYPE_SECONDS or self._is_busy()):
            return []
        self._dictating = True
        return ["dictate"]

    def released(self) -> list[str]:
        """The key came up: the end of a dictation, if one was running. Call before up()."""
        if not self._dictating:
            return []
        self._dictating, self._down_at = False, None
        return ["send"]

    def other_key(self) -> list[str]:
        self._down_at = None  # Right Ctrl + C: a shortcut, not a tap
        was, self._dictating = self._dictating, False
        return ["cancel"] if was else []

    def up(self, now: float) -> bool:
        """The key came up. True means: open the typing box."""
        tapped = self._down_at is not None and now - self._down_at <= TAP_TO_TYPE_SECONDS
        self._down_at = None
        return tapped and not self._is_busy()


class EscWatch:
    """
    Esc pressed twice quickly while Jarvis is busy means Stop. Pure logic, like
    KeyMachine. Holding Esc makes Windows repeat the key-down; a repeat is not
    a second press, so only a press after a release counts.
    """

    def __init__(self, is_busy) -> None:
        self._is_busy = is_busy
        self._held = False
        self._last_press: float | None = None

    def down(self, now: float) -> bool:
        """Esc went down. True means: stop Jarvis now."""
        if self._held:
            return False  # auto-repeat while held
        self._held = True
        if not self._is_busy():
            self._last_press = None  # an Esc while idle belongs to your app only
            return False
        if self._last_press is not None and now - self._last_press <= ESC_DOUBLE_SECONDS:
            self._last_press = None
            return True
        self._last_press = now
        return False

    def up(self) -> None:
        self._held = False


# --- the Windows side ----------------------------------------------------------
_WH_KEYBOARD_LL = 13
_WM_KEYDOWN, _WM_KEYUP, _WM_SYSKEYDOWN, _WM_SYSKEYUP = 0x0100, 0x0101, 0x0104, 0x0105
_LLKHF_INJECTED = 0x10
_MASK_KEY = 0xE8  # unassigned key code, used to stop Alt opening menu bars
# Keys that don't turn a held talk key into a shortcut: modifiers on their own
# (AltGr layouts repeat a Left Ctrl alongside a held Right Alt) and our mask key.
# Shift, Ctrl, Alt (both sides and generic), the Windows keys.
_NOT_SHORTCUT_KEYS = {0x10, 0x11, 0x12, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C, _MASK_KEY}


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


# LRESULT CALLBACK LowLevelKeyboardProc(int nCode, WPARAM wParam, LPARAM lParam)
_HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
_user32.SetWindowsHookExW.restype = ctypes.c_void_p
_user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
_user32.CallNextHookEx.restype = ctypes.c_ssize_t
_user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def _tap_mask_key() -> None:
    """Send key 0xE8 down and up (does nothing, but cancels Alt's menu-bar action)."""
    _user32.keybd_event(_MASK_KEY, 0, 0, 0)
    _user32.keybd_event(_MASK_KEY, 0, 2, 0)  # 2 = KEYEVENTF_KEYUP


def start(talk_key: str, type_key: str, is_busy, on_event, on_type, dictation: bool = False) -> None:
    """
    Start watching the keys in background threads. Either name may be "" (off).
    is_busy(): True while Jarvis is thinking or talking.
    on_event(name): the talk key's "start", "send", "cancel" and "lock"
    ("stop" is handled here directly by pressing Jarvis's brake).
    on_type(): a clean tap of the type key: open the typing box.
    dictation: holding the type key sends "dictate", then "send" (or "cancel").
    """
    talk_vk = key_code(talk_key) if talk_key else None
    type_vk = key_code(type_key) if type_key else None
    if talk_vk is not None and talk_vk == type_vk:
        raise SystemExit(f"The talk key and the type key are both '{talk_key}': pick two different keys.")
    raw: queue.Queue = queue.Queue()  # (vk, is_down, time) from the hook

    def hook(n_code, w_param, l_param):
        # Runs inside Windows' input handling: do almost nothing, return fast.
        # Every real (not injected) key is queued: a press of any other key
        # while a watched key is held turns that press into a shortcut.
        if n_code == 0:
            info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
            if not (info.flags & _LLKHF_INJECTED):
                if w_param in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
                    raw.put((info.vkCode, True, time.monotonic()))
                elif w_param in (_WM_KEYUP, _WM_SYSKEYUP):
                    raw.put((info.vkCode, False, time.monotonic()))
        return _user32.CallNextHookEx(None, n_code, w_param, l_param)

    proc = _HOOKPROC(hook)  # kept alive by the closure below; ctypes would free it otherwise

    def hook_thread() -> None:
        handle = _user32.SetWindowsHookExW(_WH_KEYBOARD_LL, proc, _kernel32.GetModuleHandleW(None), 0)
        if not handle:
            print(f"[hotkey] could not watch the keyboard (Windows error {ctypes.get_last_error()})")
            return
        said = []
        if talk_key:
            said.append(f"hold {talk_key} to talk (double-tap for hands-free, tap or Esc twice to stop)")
        if type_key:
            said.append(f"tap {type_key} to type" + (", hold it to dictate" if dictation else ""))
        print(f"[hotkey] {'; '.join(said)}")
        msg = wintypes.MSG()
        # A hook only runs while its thread is waiting for messages.
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass

    machine = KeyMachine(is_busy)
    tap = TapWatch(is_busy, dictation)
    esc = EscWatch(is_busy)

    def worker() -> None:
        held = False
        while True:
            try:
                vk, is_down, at = raw.get(timeout=0.05)
            except queue.Empty:
                events = machine.poll(time.monotonic()) + tap.poll(time.monotonic())
            else:
                events = []
                if vk == talk_vk:
                    if is_down:
                        if not held and vk in _ALT_KEYS:
                            _tap_mask_key()
                        events = machine.down(at)
                        held = True
                    else:
                        events = machine.up(at)
                        held = False
                elif vk == type_vk:
                    if is_down:
                        tap.down(at)
                        events = tap.poll(at)  # Windows repeats a held key, so the queue may never run empty
                    elif ended := tap.released():
                        events = ended
                    elif tap.up(at):
                        on_type()
                elif vk == _VK_ESCAPE:
                    dropped = tap.other_key()
                    if not is_down:
                        esc.up()
                    elif esc.down(at):
                        events = ["stop"]
                    else:
                        events = machine.other_key()
                    events = dropped + events
                elif is_down and vk not in _NOT_SHORTCUT_KEYS:
                    events = tap.other_key() + machine.other_key()
            for event in events:
                if event == "stop":
                    # Logged, so a surprise stop can be traced to its key later.
                    print("[hotkey] stop: Esc twice" if vk == _VK_ESCAPE else "[hotkey] stop: talk key tapped while busy")
                    stop.stop_everything()
                else:
                    on_event(event)

    def keep_working() -> None:
        # One failed action (a refused keybd_event, an error inside a stop
        # callback) used to end this thread, and the talk key was then dead
        # until Jarvis restarted. Now it is logged in full and the next key
        # press works. A key that was held at that moment counts as released.
        while True:
            try:
                worker()
            except Exception:
                print(f"[hotkey] a key press failed:\n{traceback.format_exc()}")

    threading.Thread(target=hook_thread, daemon=True, name="hotkey-hook").start()
    threading.Thread(target=keep_working, daemon=True, name="hotkey").start()
