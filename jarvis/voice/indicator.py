"""
indicator.py: Jarvis's on-screen display: one capsule of dark glass at the top
centre of the screen that changes shape to fit what it says.

This file is the WINDOW and the messages other threads send it. How it looks
is in hud.py, which draws pictures and knows nothing about windows.

What you can do with it:
- Hover the small capsule: Talk, Type and Settings, each showing the key that
  does the same. Click the glyph (or the small capsule) to talk, or to stop
  Jarvis while it is busy.
- Type: the command bar finds apps, routines, commands and earlier requests
  while you type, and answers sums and conversions on the spot (suggest.py).
  Up and Down choose, Enter does it, Tab completes it.
- While a timer runs, the small capsule shows the time left.
- Drag or throw it anywhere; the place is saved in data/orb.json (Settings >
  "Position on screen" resets it). In the lower half of the screen it opens
  upwards, and it never runs off the edge.
- A reply stays long enough to read, and longer while the mouse is on it. The
  ring round its button shows the time left. Scroll a long one with the wheel,
  copy it with the button, or click it away.
- When Jarvis asks "Shall I...?", answer with the Yes and No buttons.
- An error says what went wrong and offers to try again.

The window never takes focus from your work and is hidden from screenshots
(WDA_EXCLUDEFROMCAPTURE), so Jarvis never sees itself when it looks at your
screen. Typing does need the keyboard, so a tiny invisible text field takes
the keys while the typing box is open, and hud.py draws what is in it.

Why it moves smoothly: every size and position is a spring (see Spring), so a
change half-way bends the motion instead of making it jump.
"""

import ctypes
from ctypes import wintypes
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from jarvis import glance, stop
from jarvis.glance import Glance
from jarvis.voice import glass, hud
from jarvis.voice.glitches import GlitchLog
from jarvis.voice.hud import Card, Look, Notice, Snapshot, layout_card  # noqa: F401 (used by others through here)

TAU = 2 * math.pi
# Drawing refused by Windows skips a frame; this logs that at most once a
# minute instead of 60 times a second (see glitches.py and tick() in _run).
_glitches = GlitchLog("hud")

# --- shared state written by voice/brain threads, read by the overlay thread ---
_state_lock = threading.Lock()
state = "idle"  # idle | listening | thinking | speaking | replying | stopped | error
_status_text = ""  # what Jarvis is doing, e.g. "Opening excalidraw.com"
_status_since = 0.0  # when it started doing that
_caption_text = ""  # your live words while listening / the request while thinking / the spoken sentence
_reply_text = ""  # Jarvis's text reply (text mode), kept on screen until read
_reply_until = 0.0  # monotonic time until which an idle overlay keeps showing the reply
_steps: list[tuple[str, float]] = []  # what this request has finished doing: (what, seconds)
_notice: Notice | None = None  # an error or a message, shown until read
_notice_until = 0.0
_retry_text = ""  # the request the "Try again" button sends once more
_deadline: tuple[float, float] | None = None  # the microphone closes at [1], counting since [0]
_boot: float | None = None  # how far the start-up is (0..1), None once Jarvis is ready
_thinking_started: float | None = None
mic_rms = 0.0  # loudness of the latest microphone chunk, 0..1 of full scale
_speech: tuple[float, np.ndarray, float] | None = None
_talk_handler = None  # what clicking the glyph or Talk does (set by main.py)
_type_handler = None  # what pressing Enter in the typing box does with the text (set by main.py)
_open_question = None  # fn() -> the yes/no question waiting for you, or None (approval.waiting, set by main.py)
_question: tuple[str, float] = ("", 0.0)  # that question, and until when it stays on an idle screen
QUESTION_SECONDS = 60.0  # how long that is: long enough to notice it and decide
_is_paused = None  # fn() -> True while listening is paused (set by main.py)
_live = None  # fn() -> (time left, total, how many more) of the next timer, or None (reminders.live, set by main.py)
_suggest = None  # fn(text) -> the rows under the typing box (suggest.find, set by main.py)
_glance: Glance | None = None  # the answer of this request as a picture (jarvis/glance.py)
_glance_alone = False  # ...and it says everything there is to say
_resume = None  # fn(): start listening again, for the "Resume listening" button (set by main.py)

# Words that say what MODE Jarvis is in rather than a step it takes, so they
# are not listed among the finished steps.
_NOT_STEPS = ("thinking", "listening", "speaking", "stopped", "error", "hands-free", "loading speech")


def set_talk_handler(fn) -> None:
    """Register the function the glyph and the Talk button call."""
    global _talk_handler
    _talk_handler = fn


_typing_requested = threading.Event()  # the type key was tapped (hotkey.py's thread)


def request_typing() -> None:
    """Open the typing box (the type key, Right Ctrl). Safe from any thread:
    the overlay's own thread picks it up on its next frame (<= 50 ms)."""
    _typing_requested.set()


def set_type_handler(fn) -> None:
    """Register the function that gets the text typed into the box (fn(text))."""
    global _type_handler
    _type_handler = fn


def set_sources(question=None, paused=None, resume=None, live=None, suggest=None) -> None:
    """
    Register what the overlay looks up each frame (the yes/no question that
    waits for you, whether listening is paused, the running timer), what the
    typing box asks while you type, and the function that ends the pause.
    Handed in by main.py because the modules that know import this one
    (importing them here would be a circle).
    """
    global _open_question, _is_paused, _resume, _live, _suggest
    _open_question, _is_paused, _resume, _live, _suggest = question, paused, resume, live, suggest


def set_glance(card: Glance) -> None:
    """Show this answer as a picture, together with the reply that follows (glance.show calls this)."""
    global _glance, _glance_alone
    with _state_lock:
        _glance, _glance_alone = card, False


def glance_says_it_all() -> None:
    """The reply only repeats the picture ("Volume is 30%."): speak it, but don't write it under the picture as well."""
    global _glance_alone
    with _state_lock:
        _glance_alone = _glance is not None


def set_state(new_state: str) -> None:
    """Switch the overlay's mode. A new request starts the clock and an empty list of steps."""
    global state, _thinking_started, _deadline, _notice, _status_text, _glance
    with _state_lock:
        if new_state == "thinking" and _thinking_started is None:
            _thinking_started = time.monotonic()
            _steps.clear()
            _status_text = ""  # the last request's words are not a step of this one
            _glance = None  # nor is its picture this one's answer
        elif new_state in ("idle", "listening", "stopped", "error"):
            _thinking_started = None
        if new_state in ("listening", "thinking"):
            _notice = None  # you moved on: the old message goes
        _deadline = None
        state = new_state


def get_state() -> str:
    with _state_lock:
        return state


def set_status(label: str) -> None:
    """
    Say what Jarvis is doing ("Opening excalidraw.com"). What it was doing
    before then counts as finished and joins the list of steps.
    """
    global _status_text, _status_since
    label = (label or "").strip()
    now = time.monotonic()
    with _state_lock:
        if label == _status_text:
            return
        if _status_text and _thinking_started is not None and not _status_text.lower().startswith(_NOT_STEPS):
            _steps.append((_status_text, now - _status_since))
        _status_text, _status_since = label, now


def set_caption(text: str) -> None:
    """Set your words while listening or thinking, or the sentence being spoken."""
    global _caption_text
    with _state_lock:
        _caption_text = " ".join((text or "").split())


def set_deadline(seconds: float | None) -> None:
    """The microphone closes in this many seconds unless you speak: the ring runs down. None = no limit."""
    global _deadline
    now = time.monotonic()
    with _state_lock:
        _deadline = (now, now + seconds) if seconds else None


def set_boot(progress: float | None) -> None:
    """How far Jarvis's start-up is, 0..1 (a line fills in the small capsule); None = ready."""
    global _boot
    _boot = progress


def reading_seconds(text: str) -> float:
    """
    How long to leave a text reply on screen: a moment to notice it plus
    about 220 words a minute (a comfortable reading pace).
    """
    return 1.0 + 0.27 * len(text.split())


def set_reply(text: str) -> None:
    """
    Show Jarvis's text reply (text mode). It stays after the conversation
    ends for its reading time. An empty text clears it at once.
    Line breaks are kept (a list stays a list); other runs of spaces are not.
    """
    global _reply_text, _reply_until, _glance
    text = "\n".join(" ".join(line.split()) for line in (text or "").strip().splitlines())
    with _state_lock:
        _reply_text = text
        # A picture is quicker to read than its sentence, but it is worth a longer look.
        reading = max(reading_seconds(text), 0.0 if _glance is None else 2.4 if _glance.level is not None else 6.0)
        _reply_until = time.monotonic() + reading + 0.6 if text else 0.0
        if not text:
            _glance = None


def set_notice(title: str, why: str = "", *, bad: bool = True, buttons: tuple[str, ...] = (), retry: str = "") -> None:
    """
    Tell the user something that isn't a reply: an error, or "listening is
    paused". It stays until read, also when Jarvis is idle again, and goes
    when a new request starts.
    buttons: "retry" (sends `retry` once more), "log", "settings".
    """
    global _notice, _notice_until, _retry_text
    with _state_lock:
        _notice = Notice(title, why, bad, buttons)
        _notice_until = time.monotonic() + max(6.0 if buttons else 3.0, reading_seconds(f"{title} {why}") + 1.5)
        _retry_text = retry


def clear_notice() -> None:
    global _notice
    with _state_lock:
        _notice = None


def _hold(seconds: float) -> None:
    """The mouse is on the plate: don't let what you are reading run out."""
    global _reply_until, _notice_until
    with _state_lock:
        if _reply_text:
            _reply_until += seconds
        if _notice:
            _notice_until += seconds


def set_speech(samples: np.ndarray, rate: int) -> None:
    """Precompute a 30 ms loudness envelope just before audio playback begins (voice mode)."""
    global _speech
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    frame = max(1, int(rate * 0.03))
    usable = len(samples) // frame * frame
    if usable == 0:
        return
    rms = np.sqrt((samples[:usable].reshape(-1, frame) ** 2).mean(axis=1))
    peak = float(rms.max()) or 1.0
    _speech = (time.monotonic(), rms / peak, 0.03)


def clear_speech() -> None:
    global _speech
    _speech = None


def _speech_level() -> float:
    snap = _speech
    if snap is None:
        return 0.0
    start, env, step = snap
    i = int((time.monotonic() - start) / step)
    return float(env[i]) if 0 <= i < len(env) else 0.0


def _speech_progress() -> float | None:
    """How far through the clip being spoken Jarvis is (0..1), or None if not speaking."""
    snap = _speech
    if snap is None:
        return None
    start, env, step = snap
    return min(max((time.monotonic() - start) / (len(env) * step), 0.0), 1.0)


def dismiss() -> None:
    """You clicked the words away, or answered them: nothing lingers."""
    global _question
    set_reply("")
    clear_notice()
    with _state_lock:
        _question = (_question[0], 0.0)


def _snapshot() -> Snapshot:
    global _question
    waiting = " ".join(((_open_question and _open_question()) or "").split())
    with _state_lock:
        if waiting != _question[0]:
            _question = (waiting, time.monotonic() + QUESTION_SECONDS)
        reply, until = _reply_text, _reply_until
        if waiting and waiting in reply:
            until = max(until, _question[1])  # a question stays longer than an answer
        elif waiting and state in ("idle", "listening") and time.monotonic() < _question[1]:
            reply, until = waiting, _question[1]  # it was only spoken, or another program asks
        # The Yes and No buttons only ever show under the very question they
        # answer. Without this check, a question that arrives from another
        # program would put them under an unrelated reply.
        asking = bool(waiting) and waiting in reply
        return Snapshot(state, _status_text, _caption_text, reply, until, _thinking_started,
                        tuple(_steps), _notice, _notice_until, asking, _glance, _glance_alone)


# --- motion: springs ------------------------------------------------------------
class Spring:
    """
    A value that follows its target like a damped spring (Apple's fluid-
    interface model, WWDC 2018). Two knobs instead of physics constants:
      response: roughly how many seconds it takes to get there (lower = snappier);
      damping:  1.0 = arrives without overshooting (the calm default),
                below 1 = overshoots a little and settles.
    Why not a fixed-length tween: a tween restarts from its start when the
    target changes mid-way, which shows as a jump. A spring keeps its current
    position and speed and simply heads somewhere new, so motion never breaks.
    """

    def __init__(self, value: float, response: float, damping: float = 1.0) -> None:
        self.value = self.target = float(value)
        self.velocity = 0.0
        self.response, self.damping = response, damping

    def step(self, dt: float) -> float:
        if self.response <= 0:  # animations off: be there at once
            self.value, self.velocity = self.target, 0.0
            return self.value
        stiffness = (TAU / self.response) ** 2
        friction = 4 * math.pi * self.damping / self.response
        # Small fixed steps keep a stiff spring stable even after a slow frame.
        steps = max(1, math.ceil(min(dt, 0.1) / (1 / 240)))
        h = min(dt, 0.1) / steps
        for _ in range(steps):
            self.velocity += (-stiffness * (self.value - self.target) - friction * self.velocity) * h
            self.value += self.velocity * h
        return self.value

    def jump(self, value: float) -> None:
        """Be there now, without moving."""
        self.value = self.target = float(value)
        self.velocity = 0.0

    def settled(self, tolerance: float = 0.01) -> bool:
        return abs(self.value - self.target) < tolerance and abs(self.velocity) < tolerance * 4


def _animations_on() -> bool:
    """Windows' own "Animation effects" switch (Settings > Accessibility > Visual effects)."""
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


class _AutoLevel:
    """Adapts mic loudness between the room's noise floor and your peak speech (0..1)."""

    def __init__(self):
        self.peak, self.room = -30.0, -60.0

    def step(self, db: float, dt: float) -> float:
        self.peak = db if db > self.peak else self.peak + (db - self.peak) * (1 - math.exp(-dt / 3.0))
        tau = 0.3 if db < self.room else 6.0
        self.room += (db - self.room) * (1 - math.exp(-dt / tau))
        top = max(self.peak, self.room + 16, -50.0)
        return float(np.clip((db - self.room - 3) / (top - self.room - 3), 0, 1))


# --- Win32 helpers ------------------------------------------------------------------------
class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint32), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", ctypes.c_uint32)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class _UPDATELAYEREDWINDOWINFO(ctypes.Structure):
    """What UpdateLayeredWindowIndirect takes: like UpdateLayeredWindow, plus prcDirty,
    the only rectangle Windows needs to copy."""

    _fields_ = [
        ("cbSize", wintypes.DWORD), ("hdcDst", wintypes.HDC), ("pptDst", ctypes.POINTER(wintypes.POINT)),
        ("psize", ctypes.POINTER(wintypes.SIZE)), ("hdcSrc", wintypes.HDC), ("pptSrc", ctypes.POINTER(wintypes.POINT)),
        ("crKey", wintypes.COLORREF), ("pblend", ctypes.POINTER(_BLENDFUNCTION)), ("dwFlags", wintypes.DWORD),
        ("prcDirty", ctypes.POINTER(wintypes.RECT)),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


# Our own handles to the Windows libraries (the CLAUDE.md "ctypes rule"):
# argtypes set on the shared ctypes.windll objects apply to the whole process.
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)
_u32.GetDC.argtypes = [wintypes.HWND]
_u32.GetDC.restype = wintypes.HDC
_u32.UpdateLayeredWindowIndirect.argtypes = [wintypes.HWND, ctypes.POINTER(_UPDATELAYEREDWINDOWINFO)]
_u32.UpdateLayeredWindowIndirect.restype = wintypes.BOOL
_u32.GetForegroundWindow.restype = wintypes.HWND
_u32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_u32.GetAncestor.restype = ctypes.c_void_p
_u32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
_u32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
_u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
_u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
_u32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_u32.SetWindowDisplayAffinity.restype = ctypes.c_bool
_u32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
_u32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_uint]
_u32.keybd_event.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_size_t]
_u32.keybd_event.restype = None
_u32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
_u32.MonitorFromWindow.restype = wintypes.HANDLE
_u32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
_u32.MonitorFromPoint.restype = wintypes.HANDLE
_u32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
_u32.GetDpiForSystem.argtypes = []
_u32.GetDpiForSystem.restype = wintypes.UINT
_g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_g32.CreateCompatibleDC.restype = wintypes.HDC
_g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                  wintypes.HANDLE, wintypes.DWORD]
_g32.CreateDIBSection.restype = wintypes.HBITMAP
_g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_g32.SelectObject.restype = wintypes.HGDIOBJ


def _work_area(monitor) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of a monitor without its taskbar."""
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not _u32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    r = info.rcWork
    return r.left, r.top, r.right, r.bottom


def _active_work_area() -> tuple[int, int, int, int]:
    """The work area of the monitor you're working on."""
    return _work_area(_u32.MonitorFromWindow(_u32.GetForegroundWindow(), 2))  # 2 = the nearest one


def _work_area_at(x: int, y: int) -> tuple[int, int, int, int]:
    """The work area of the monitor this point is on, or of the nearest one if it is on none."""
    return _work_area(_u32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), 2))


class _LayeredSurface:
    """
    Draws whole frames, with per-pixel transparency, onto a window
    (UpdateLayeredWindow). Windows blends each pixel with what is behind it,
    and a click on a fully see-through pixel goes to the window underneath.
    """

    def __init__(self, hwnd: int, w: int, h: int) -> None:
        self.hwnd, self.w, self.h = hwnd, w, h
        self._screen_dc = _u32.GetDC(None)
        self._dc = _g32.CreateCompatibleDC(self._screen_dc)
        header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=w,
                                   biHeight=-h, biPlanes=1, biBitCount=32)  # negative height: rows top-down
        self._bits = ctypes.c_void_p()
        bitmap = _g32.CreateDIBSection(self._screen_dc, ctypes.byref(header), 0, ctypes.byref(self._bits), None, 0)
        if not bitmap:
            raise ctypes.WinError(ctypes.get_last_error())
        _g32.SelectObject(self._dc, bitmap)  # kept for the overlay's whole life

    def show(self, frame: np.ndarray, x: int, y: int, dirty: tuple[int, int, int, int] | None = None) -> None:
        """
        Put `frame` (H x W x 4 premultiplied BGRA, uint8) on screen with its
        top-left at (x, y). dirty: (left, top, right, bottom) of the pixels
        that changed since the last call; None = all of them. Copying and
        composing only those is most of what keeps the CPU use low.
        """
        frame = np.ascontiguousarray(frame)  # (already is; this only guards the raw copy below)
        if frame.nbytes != self.w * self.h * 4:
            raise ValueError(f"frame is {frame.shape}, the window is {self.h} x {self.w}")
        x0, y0, x1, y1 = dirty or (0, 0, self.w, self.h)
        # Copy the changed rows' changed part straight into the window's bitmap,
        # one 32-bit number per pixel.
        bitmap = (ctypes.c_uint32 * (self.w * self.h)).from_address(self._bits.value)
        np.ctypeslib.as_array(bitmap).reshape(self.h, self.w)[y0:y1, x0:x1] = frame.view(np.uint32)[y0:y1, x0:x1, 0]
        blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, use the pixels' own alpha
        changed = wintypes.RECT(x0, y0, x1, y1)
        info = _UPDATELAYEREDWINDOWINFO(
            ctypes.sizeof(_UPDATELAYEREDWINDOWINFO), self._screen_dc, ctypes.pointer(wintypes.POINT(x, y)),
            ctypes.pointer(wintypes.SIZE(self.w, self.h)), self._dc, ctypes.pointer(wintypes.POINT(0, 0)), 0,
            ctypes.pointer(blend), 2,  # ULW_ALPHA
            ctypes.pointer(changed) if dirty else None)
        if not _u32.UpdateLayeredWindowIndirect(self.hwnd, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())


# --- where the capsule sits -----------------------------------------------------------------
_ORB_POS = Path(__file__).resolve().parents[2] / "data" / "orb.json"
_REST_Y = 32  # the middle of the first row, this far below the top of the screen (logical px)


def _load_orb_pos() -> tuple[int, int] | None:
    """The capsule's saved screen position (the middle of its first row), or None if it was never moved."""
    try:
        data = json.loads(_ORB_POS.read_text(encoding="utf-8"))
        return int(data["x"]), int(data["y"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        # A damaged or locked file must not kill the overlay thread: the position is only a convenience.
        print(f"[hud] ignoring damaged {_ORB_POS.name} ({e}); using the default position")
        return None


def _save_orb_pos(x: int, y: int) -> None:
    try:
        _ORB_POS.write_text(json.dumps({"x": x, "y": y}), encoding="utf-8")
    except OSError as e:  # e.g. a sync program holds the file: it still moves, it just isn't remembered
        print(f"[hud] couldn't save the overlay's position: {e}")


def keep_on_screen(x: float, y: float, area: tuple[int, int, int, int], k: float) -> tuple[int, int]:
    """The nearest point to (x, y) where the small capsule, and one row of the open one, are inside this work area."""
    across, down = (hud.REST_W / 2 + 6) * k, hud.ROW / 2 * k
    left, top, right, bottom = area
    return (int(min(max(x, left + across), right - across)), int(min(max(y, top + down), bottom - down)))


def sideways(x: float, shape: hud.Shape, area: tuple[int, int, int, int], k: float) -> float:
    """How far (px) an open capsule must slide so it stays inside the work area."""
    left, _, right, _ = area
    if (over := x + shape.right * k - (right - 10)) > 0:
        return -over
    if (over := (left + 10) - (x + shape.left * k)) > 0:
        return over
    return 0.0


def thrown_to(x: float, y: float, vx: float, vy: float) -> tuple[float, float]:
    """
    Where something let go at this speed (px a second) comes to rest: Apple's
    scrolling formula, with a quick slow-down. A small flick carries it far.
    """
    keeps = 0.99  # the part of the speed that is left after each millisecond
    return x + vx / 1000 * keeps / (1 - keeps), y + vy / 1000 * keeps / (1 - keeps)


def clock_face(seconds: float) -> str:
    """Time left as "4:59" or "1:04:59". Rounded up, so a 5 minute timer starts at 5:00 and ends at 0:00."""
    left = max(0, math.ceil(seconds))
    return f"{left // 3600}:{left // 60 % 60:02d}:{left % 60:02d}" if left >= 3600 else f"{left // 60}:{left % 60:02d}"


# --- the window ------------------------------------------------------------------------
def _run(show_hud: bool, show_idle_orb: bool, keys: tuple[str, str] = ("", ""), see_through: bool = True) -> None:
    import tkinter as tk

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass  # already set by another part of Jarvis
    k = _u32.GetDpiForSystem() / 96  # the screen's scale: 1.0 at 100%, 1.5 at 150%
    renderer = hud.Renderer(k)

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.0)  # invisible until the first frame is drawn

    # --- where the capsule is ---------------------------------------------------------
    def default_centre() -> tuple[int, int]:
        """Top centre of the screen you're working on: where the eye goes for status."""
        left, top, right, _ = _active_work_area()
        return left + (right - left) // 2, int(top + _REST_Y * k)

    saved = _load_orb_pos()
    place: dict = {"at": saved or default_centre(), "custom": saved is not None, "area": None, "up": False}

    def settle() -> None:
        """
        Find the monitor the capsule is on and keep it fully visible there. A
        place saved on a screen that is unplugged now lands on the nearest one.
        The saved file is left alone, so it goes back when that screen does.
        """
        place["area"] = area = _work_area_at(*place["at"])
        place["at"] = keep_on_screen(*place["at"], area, k)
        # In the lower part of the screen it opens upwards.
        place["up"] = place["at"][1] > area[1] + (area[3] - area[1]) * 0.6

    settle()

    def window_xy(slide: float = 0.0, up: bool = False) -> tuple[int, int]:
        cy = hud.CH - hud.CY if up else hud.CY
        return int(place["at"][0] - hud.CX * k + slide), int(place["at"][1] - cy * k)

    wx, wy = window_xy()
    root.geometry(f"{renderer.w}x{renderer.h}+{wx}+{wy}")
    root.update_idletasks()

    # Non-activating (never steals focus), not in Alt+Tab, hidden from screenshots.
    hwnd = _u32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2) or ctypes.c_void_p(root.winfo_id())
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_LAYERED = 0x80, 0x08000000, 0x00080000
    exstyle = _u32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    # Per-pixel transparency refuses a window whose transparency was set the
    # simple way ("-alpha" above). Switching the layered style off and on resets that.
    _u32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle & ~WS_EX_LAYERED)
    _u32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_LAYERED)
    hidden = _u32.SetWindowDisplayAffinity(hwnd, 0x00000011)  # WDA_EXCLUDEFROMCAPTURE
    # The glass shows a capture of what is behind this window. If Windows would
    # not hide the window from captures (it can refuse over remote desktop), the
    # capsule would see itself, like two facing mirrors: then it stays solid.
    if see_through and not hidden:
        print("[hud] Windows won't hide the display from captures here, so the capsule is solid, not glass")
    backdrop = glass.Backdrop(renderer.w, renderer.h, k) if see_through and hidden else None
    surface = _LayeredSurface(hwnd, renderer.w, renderer.h)
    blank = np.zeros((renderer.h, renderer.w, 4), np.uint8)
    surface.show(blank, wx, wy)

    # --- the invisible text field that takes the keys while typing ----------------
    # The overlay window never takes focus, so typing goes to a separate,
    # fully transparent window holding a tkinter Entry; hud.py draws its text.
    keys_win = tk.Toplevel(root)
    keys_win.overrideredirect(True)
    keys_win.attributes("-alpha", 0.0)
    keys_win.attributes("-topmost", True)
    keys_win.geometry("1x1+0+0")
    entry = tk.Entry(keys_win)
    entry.pack()
    keys_win.withdraw()
    keys_win.update_idletasks()
    keys_hwnd = _u32.GetAncestor(ctypes.c_void_p(keys_win.winfo_id()), 2) or ctypes.c_void_p(keys_win.winfo_id())
    _u32.SetWindowDisplayAffinity(keys_hwnd, 0x00000011)
    typing: dict = {"open": False, "previous": None, "draft": "", "sent": [], "back": 0,
                    "asked": None, "results": (), "pick": -1}  # what was looked up last, what it found, which row is chosen

    def open_typing() -> None:
        # The overlay never takes focus, so the window in front is still yours; remember it.
        typing["previous"] = _u32.GetForegroundWindow()
        keys_win.geometry(f"1x1+{place['at'][0]}+{place['at'][1]}")
        keys_win.deiconify()
        # Windows lets a program take the keyboard only if it got the last
        # input. After a click on the overlay it did; after the type key it
        # did NOT (a keyboard hook only watches keys). Sending one key that
        # means nothing (0xE8, the same "mask key" hotkey.py uses against
        # Alt's menu bar) makes us the last input, so the box gets the keys.
        _u32.keybd_event(0xE8, 0, 0, 0)
        _u32.keybd_event(0xE8, 0, 2, 0)  # 2 = key up
        keys_win.focus_force()
        entry.focus_set()
        entry.insert(0, typing["draft"])  # what you were typing when it closed
        typing.update(open=True, draft="", back=0, asked=None, results=(), pick=-1)

    def close_typing(give_back: bool = True) -> None:
        if not typing["open"]:
            return
        typing["open"] = False
        typing["draft"] = entry.get()  # closed without sending: kept for next time
        entry.delete(0, "end")
        keys_win.withdraw()
        # Hand the keyboard back to the window you were in, so "type my email
        # here" acts on it and your next keys land there.
        if give_back and typing["previous"]:
            _u32.SetForegroundWindow(typing["previous"])

    def look_up() -> None:
        """What you typed changed: find what it could mean. Runs in this thread, so suggest.find must take a few ms at most."""
        text = entry.get()
        if text == typing["asked"]:
            return
        typing["asked"] = text
        typing["results"] = tuple(_suggest(text)) if _suggest is not None and text.strip() else ()
        # The first row is chosen when it is what you most likely mean
        # (suggest.py puts such a row first and marks it); Enter then takes it.
        typing["pick"] = 0 if typing["results"] and typing["results"][0].sure else -1

    def send_typing(_event=None, pick: int | None = None) -> None:
        """Enter, the round button (pick=-1: the text as it is) or a click on a row."""
        look_up()
        text = entry.get().strip()
        chosen = typing["pick"] if pick is None else pick
        if 0 <= chosen < len(typing["results"]):
            text = typing["results"][chosen].run
        close_typing()
        typing["draft"] = ""
        if text:
            typing["sent"] = [t for t in typing["sent"] if t != text][-19:] + [text]
            say(text)

    def step_through(step: int) -> str:
        """Up (1) and Down (-1): through the rows; without rows, through what you sent before, like a terminal."""
        if typing["results"]:
            typing["pick"] = min(max(typing["pick"] - step, -1), len(typing["results"]) - 1)
            return "break"
        typing["back"] = min(max(typing["back"] + step, 0), len(typing["sent"]))
        entry.delete(0, "end")
        if typing["back"]:
            entry.insert(0, typing["sent"][-typing["back"]])
            typing["asked"] = entry.get()  # you are walking through old requests: don't open rows under each one
        return "break"  # don't let the text field handle the key as well

    def complete(_event) -> str:
        """Tab: put the chosen row's words in the box, to change them before sending."""
        row = typing["results"][max(typing["pick"], 0)] if typing["results"] else None
        if row is not None and row.kind != "answer":
            entry.delete(0, "end")
            entry.insert(0, row.run)
        return "break"

    def typing_focus_out(_event) -> None:
        # Clicking anywhere else closes it; checked a moment later, because
        # focus moves briefly while the field opens.
        keys_win.after(150, lambda: typing["open"] and keys_win.focus_get() is None and close_typing(False))

    entry.bind("<Return>", send_typing)
    entry.bind("<Escape>", lambda _e: close_typing())
    entry.bind("<Up>", lambda _e: step_through(1))
    entry.bind("<Down>", lambda _e: step_through(-1))
    entry.bind("<Tab>", complete)
    entry.bind("<FocusOut>", typing_focus_out)

    def run_apart(fn, *args) -> None:
        """Run something outside this thread: whatever it does, the overlay keeps moving."""
        threading.Thread(target=fn, args=args, daemon=True, name="overlay-action").start()

    def say(text: str) -> None:
        """Hand Jarvis a request, exactly as if you had typed it."""
        if _type_handler is not None:
            run_apart(_type_handler, text)

    def open_settings() -> None:
        from jarvis.settings.launch import open_settings as launch  # here, so the overlay loads without it

        run_apart(launch)

    def copy_reply() -> None:
        snap = _snapshot()
        root.clipboard_clear()
        # Of a picture you want the value ("810"), not the sentence about it.
        root.clipboard_append((snap.glance.copy or snap.glance.value) if snap.glance and snap.glance_alone else snap.reply)
        look_state["copied_at"] = time.monotonic()

    # --- motion ---------------------------------------------------------------------
    # About a third of a second. Width, height and the glyph use the same
    # spring, so the capsule changes shape as ONE object (its corner radius
    # follows from its height). Opening and closing overshoot a hair, which
    # makes it feel like a thing with weight; from one card to the next it does
    # not, because words that bounce are hard to read. With Windows' animation effects
    # off, shapes change at once and the working arc stands still; only the
    # short fade of the words remains.
    moving = _animations_on()

    def spring(value: float, response: float) -> Spring:
        return Spring(value, response if moving else 0)

    lead = spring(hud.CLOSED.lead, 0.34)
    left, right = spring(hud.CLOSED.left, 0.34), spring(hud.CLOSED.right, 0.34)
    height = spring(hud.CLOSED.height, 0.34)
    appear = Spring(0.0, 0.26 if moving else 0.12)
    presence = spring(1.0 if show_idle_orb else 0.0, 0.25)  # the small capsule is there from the first frame
    slide, scroll = spring(0, 0.34), spring(0, 0.25)
    glassy = Spring(0.0, 0.30 if moving else 0)  # ink turns into glass as the first picture of the page arrives
    bar = spring(0.0, 0.32)      # a level (volume, brightness) glides to its new value
    reveal = spring(0.0, 0.55)   # how many letters of the reply are in: new words fade in, line by line
    shape_springs = (lead, left, right, height)
    springs = (*shape_springs, appear, presence, slide, scroll, glassy, bar, reveal)
    fly: list[Spring] = []       # x and y while the capsule glides on after you threw it
    meter, auto = hud.Meter(), _AutoLevel()
    tone = hud.TONES["idle"].copy()
    card_now: Card | None = None
    card_old: Card | None = None
    fade = 1.0
    hover: str | None = None
    press: dict = {"element": None, "x": 0, "y": 0, "dragging": False, "grab": (0, 0), "trail": []}
    look_state: dict = {"look": None, "left_at": 0.0, "copied_at": 0.0, "widest": 0.0, "up": False,
                        "checked": 0.0, "cursor": "", "stale": True, "at": None,
                        "said": "", "glass": False}
    last = time.monotonic()
    fast = False              # 1 ms timer resolution on (only while animating)
    winmm = ctypes.windll.winmm
    next_at = 0.0             # when the next frame is due while animating
    was_busy, was_mode = False, "idle"

    def set_fast(on: bool) -> None:
        # Windows' timer normally ticks every 15.6 ms, so after(16) really
        # waits 31 ms (32 fps). 1 ms ticks give 60 fps, but cost a little
        # battery, so only while something moves.
        nonlocal fast
        if on and not fast:
            winmm.timeBeginPeriod(1)
        elif fast and not on:
            winmm.timeEndPeriod(1)
        fast = on

    # --- the mouse ---------------------------------------------------------------------
    def element(event) -> str | None:
        return hud.element_at(look_state["look"], event.x / k, event.y / k)

    def on_motion(event) -> None:
        nonlocal hover
        if press["element"] is not None:
            hover = element(event)  # sliding off a held button takes its highlight away
            moved = math.hypot(event.x_root - press["x"], event.y_root - press["y"])
            if press["element"] in ("orb", "pill") and (press["dragging"] or moved > 4):
                press["dragging"] = True
                place["at"] = (event.x_root - press["grab"][0], event.y_root - press["grab"][1])
                place["custom"] = True
                # Where the mouse was in the last tenth of a second: its speed when you let go.
                now = time.monotonic()
                press["trail"] = [p for p in press["trail"] if now - p[0] < 0.1] + [(now, *place["at"])]
            return
        hover = element(event)
        if hover and hover.startswith("pick"):
            typing["pick"] = int(hover[4:])  # the row under the mouse is the chosen one: only ever one row is lit

    def on_leave(_event) -> None:
        nonlocal hover
        if press["element"] is None:
            hover, look_state["left_at"] = None, time.monotonic()

    def on_press(event) -> None:
        nonlocal hover
        hover = element(event)  # the highlight answers on the way down, not on release
        fly.clear()  # caught in flight: it stops in your hand
        press.update(element=hover, x=event.x_root, y=event.y_root, dragging=False,
                     trail=[], grab=(event.x_root - place["at"][0], event.y_root - place["at"][1]))

    def throw() -> None:
        """
        You let go: it glides on at the speed your hand had and comes to rest
        inside the screen. Near the middle of the screen it lands exactly on it.
        """
        x, y = place["at"]
        trail = press["trail"]
        vx = vy = 0.0
        if len(trail) > 1 and time.monotonic() - trail[-1][0] < 0.05 and (took := trail[-1][0] - trail[0][0]) > 0.005:
            vx, vy = (trail[-1][1] - trail[0][1]) / took, (trail[-1][2] - trail[0][2]) / took
        to = thrown_to(x, y, vx, vy) if moving else (x, y)
        area = _work_area_at(*to)
        tx, ty = keep_on_screen(*to, area, k)
        middle = (area[0] + area[2]) // 2
        if abs(tx - middle) < 30 * k:
            tx = middle
        for value, target, speed in ((x, tx, vx), (y, ty, vy)):
            s = Spring(value, 0.38 if moving else 0, 0.8)  # a little overshoot, because the throw had momentum
            s.target, s.velocity = target, speed
            fly.append(s)

    def on_release(event) -> None:
        pressed, dragged = press["element"], press["dragging"]
        press.update(element=None, dragging=False)
        if dragged:
            throw()
            return
        # Act on release, and only if the mouse is still on what was pressed
        # (so you can change your mind by sliding off).
        if pressed is None or pressed != element(event):
            return
        card = look_state["look"].card if look_state["look"] else None
        if pressed in ("orb", "mic"):
            close_typing(give_back=False)
            if _talk_handler is not None:
                run_apart(_talk_handler)
        elif pressed == "stop":
            run_apart(stop.stop_everything)
        elif pressed == "keys":
            open_typing()
        elif pressed == "gear":
            open_settings()
        elif pressed == "send":
            send_typing(pick=-1)
        elif pressed.startswith("pick"):
            send_typing(pick=int(pressed[4:]))
        elif pressed == "copy":
            copy_reply()
        elif pressed in ("yes", "no"):
            dismiss()  # the answer is on its way: the question goes at once
            say(pressed)
        elif pressed == "retry":
            clear_notice()
            say(_retry_text)
        elif pressed == "log":
            run_apart(os.startfile, _ORB_POS.with_name("jarvis.log"))
        elif pressed == "settings":
            clear_notice()
            open_settings()
        elif pressed == "resume":
            clear_notice()
            _resume()
        elif pressed == "pill" and card is not None and card.kind == "status" and get_state() == "idle":
            dismiss()  # click a lingering reply or message away

    def on_wheel(event) -> None:
        # One notch of the wheel is 120; scroll three lines a notch, as Windows does.
        limit = hud.max_scroll(card_now)
        scroll.target = min(max(scroll.target - event.delta / 120 * 3 * hud.BODY_H, 0.0), limit)

    root.bind("<Motion>", on_motion)
    root.bind("<B1-Motion>", on_motion)
    root.bind("<Leave>", on_leave)
    root.bind("<ButtonPress-1>", on_press)
    root.bind("<ButtonRelease-1>", on_release)
    root.bind("<MouseWheel>", on_wheel)

    # --- one frame -----------------------------------------------------------------------
    def choose_card(snap: Snapshot, now: float, busy: bool) -> Card | None:
        if typing["open"]:
            selected = None
            if entry.selection_present():
                selected = (entry.index("sel.first"), entry.index("sel.last"))
            look_up()
            return Card(kind="input", text=entry.get(), caret=entry.index("insert"), selected=selected,
                        results=typing["results"], pick=typing["pick"])
        # Most quick commands are done within a tenth of a second. Showing
        # "Thinking" for that long would only be a flash between two cards.
        if (busy and snap.state == "thinking" and card_now is not None and card_now.kind != "live" and snap.thinking_started
                and now - snap.thinking_started < 0.15):
            return card_now
        card = layout_card(snap, now) if busy or snap.state == "idle" else None
        if card is not None:
            if card.copy and now - look_state["copied_at"] < 1.4:
                card = Card(**{**card.__dict__, "copied": True})
            return card
        if show_idle_orb and (hover is not None or now - look_state["left_at"] < 0.45) and not press["dragging"]:
            return Card(kind="controls", keys=keys)
        if show_idle_orb and _live is not None and (timer := _live()) is not None:
            remaining, total, more = timer
            return Card(kind="live", title=clock_face(remaining), timer=f"+{more}" if more else "", part=remaining / total)
        return None

    def ring_level(snap: Snapshot, now: float, busy: bool, card: Card | None) -> float:
        """How much of the time ring is lit (see the top of hud.py)."""
        if snap.state == "speaking":
            return _speech_progress() or 0.0
        if snap.state == "listening" and (deadline := _deadline):
            return min(1.0, max(0.0, (deadline[1] - now) / (deadline[1] - deadline[0])))
        if not busy and card is not None and card.kind == "status":
            until = snap.notice_until if (snap.notice and now < snap.notice_until) else snap.reply_until
            return min(1.0, (until - now) / 8)  # full until the last 8 seconds, then it runs down
        return 0.0

    def draw() -> int:
        """Work out and draw one frame; returns how many ms to wait before the next."""
        nonlocal last, card_now, card_old, fade, tone, was_busy, was_mode, next_at
        now = time.monotonic()
        dt, last = min(now - last, 0.1), now
        snap = _snapshot()
        busy = snap.state != "idle" and show_hud  # JARVIS_INDICATOR=false: the small capsule only
        if _typing_requested.is_set():
            _typing_requested.clear()
            if not busy and not typing["open"]:
                open_typing()
        if busy and not was_busy:
            close_typing()  # a voice request started: typing gives way
            if not place["custom"]:
                place["at"] = default_centre()  # follow you to the monitor you're on
            settle()
            _u32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)  # back on top
        elif now - look_state["checked"] > 3 and not press["dragging"] and not fly:
            look_state["checked"] = now
            settle()  # a monitor may have been unplugged, or its scale or taskbar changed
        was_busy = busy
        if not busy and hover not in (None, "orb"):
            _hold(dt)  # you are reading: time stands still

        if fly:  # thrown: gliding to where it will rest
            place["at"] = (round(fly[0].step(dt)), round(fly[1].step(dt)))
            if all(s.settled(0.5) for s in fly):
                fly.clear()
                settle()
                _save_orb_pos(*place["at"])

        # What to show.
        card = choose_card(snap, now, busy)
        mode = snap.state if busy else "idle"
        if not busy and card is not None and card.kind == "status":
            mode = "error" if (snap.notice and snap.notice.bad and now < snap.notice_until) else "replying"
        elif not busy and _is_paused and _is_paused():
            mode = "stopped"  # listening is paused: two grey bars on the small capsule
        if card is not None and card.kind == "live":
            mode, meter.part = "live", card.part
        if (card.fade_key() if card else None) != (card_now.fade_key() if card_now else None):
            card_old = card_now if (card_now is not None and fade > 0.5) else card_old
            fade = 0.0 if card_now is not None else 1.0
            scroll.target = scroll.value = 0.0  # new words are read from the top
        if (card is None) != (card_now is None or appear.target == 0):
            for s in shape_springs:
                s.damping = 0.80  # opening or closing
        elif card is not None and card_now is not None and card.kind != card_now.kind:
            for s in shape_springs:
                s.damping = 0.90
        elif card is not None and shape_springs[0].damping < 1 and all(s.settled() for s in shape_springs):
            for s in shape_springs:
                s.damping = 1.0
        # The reply's words fade in as they arrive. A reply that got longer
        # goes on from where it was; a new one starts from its first letter.
        words = "\n".join(card.lines) if card is not None and card.kind == "status" and card.voice == "jarvis" else ""
        if words[:12] != look_state["said"][:12]:
            reveal.jump(0.0)
        if words:
            reveal.target = len(words) + 26.0
        look_state["said"] = words or look_state["said"]
        if card is not None:
            if card_now is None:
                look_state["up"] = place["up"]  # decided as it opens, so it never flips over while open
            card_now = card
        fade = min(1.0, fade + dt / 0.16)

        # The capsule only gets wider during one request: shrinking and growing
        # with every new step would make the words jump about.
        fresh = mode != was_mode and mode in ("listening", "error", "stopped")
        if card is None or card.kind != "status" or fresh:
            look_state["widest"] = 0.0
        was_mode = mode
        shape = hud.shape_for(card, look_state["widest"])
        if card is not None and card.kind == "status":
            look_state["widest"] = shape.right - shape.left
        lead.target, left.target, right.target, height.target = shape.lead, shape.left, shape.right, shape.height
        slide.target = sideways(place["at"][0], shape, place["area"], k) if card is not None else 0.0
        appear.target = 1.0 if card is not None else 0.0
        presence.target = 1.0 if (card is not None or show_idle_orb or _boot is not None) else 0.0

        # The glass: ask for pictures of the page only while a card is open.
        x, y = window_xy(slide.value, look_state["up"])
        pane = None
        if backdrop is not None:
            open_card = card is not None and card.kind != "live"
            if open_card and not look_state["glass"]:
                look_state["glass"] = glass.allowed()  # asked each time it opens, so the Windows switch works at once
            if open_card and look_state["glass"]:
                backdrop.look(x, y)
                pane = backdrop.pane
                glassy.target = 1.0 if pane is not None else 0.0
            else:
                glassy.target = 0.0
                pane = backdrop.pane if glassy.value > 0.02 else None
                if pane is None and look_state["glass"]:
                    backdrop.rest()
                    look_state["glass"] = False
        level_card = card if card is not None and hud.is_level(card) else None
        if level_card is not None:
            if card_old is None and appear.value < 0.05:
                bar.jump(level_card.glance.level)
            bar.target = level_card.glance.level

        # Loudness moves the bars: your voice while listening, Jarvis's while speaking.
        if snap.state == "listening":
            level = auto.step(20 * math.log10(max(mic_rms, 1e-6)), dt)
        elif snap.state == "speaking":
            level = _speech_level()
        else:
            level = 0.0
        target = hud.TONES.get(mode, hud.TONES["idle"])
        tone = tone + (target - tone) * min(1.0, dt / 0.12)
        meter.advance(dt, level, moving)
        for spring_ in springs:
            spring_.step(dt)

        pressed = press["element"] if press["element"] == hover and not press["dragging"] else None
        look = Look(lead=lead.value, left=left.value, right=right.value, height=height.value,
                    presence=min(1.0, max(0.0, presence.value)), appear=min(1.0, max(0.0, appear.value)),
                    card=card_now if appear.value > 0.01 else None, old_card=card_old if fade < 1.0 else None,
                    fade=fade, hover=hover, pressed=pressed, caret_on=(now % 1.06) < 0.62, scroll=scroll.value,
                    up=look_state["up"], tone=tone, pane=pane, glassy=min(1.0, max(0.0, glassy.value)), at=(x, y),
                    reveal=reveal.value if words and reveal.value < len(words) + 24 else math.inf,
                    level=min(1.0, max(0.0, bar.value)) if hud.is_level(card_now) else None)
        if appear.value <= 0.01 and appear.target == 0:
            card_now, card_old = None, None
        cursor = "hand2" if hover not in (None, "pill") else ""
        if cursor != look_state["cursor"]:
            look_state["cursor"] = cursor
            root.configure(cursor=cursor)

        # Two speeds. The shape in motion gets 60 frames a second; when only
        # the glyph moves (bars, the working arc) 30 look the same and cost half.
        morphing = bool(fly) or not all(s.settled() for s in springs) or fade < 1.0 or np.abs(target - tone).max() > 0.004
        animating = busy or morphing
        set_fast(animating)
        ring = ring_level(snap, now, busy, card)
        if look.presence < 0.01 and look.card is None:  # nothing to show at all
            if look_state["at"] is not None:
                surface.show(blank, x, y)
                look_state["at"], look_state["stale"] = None, True
        else:
            frame = renderer.frame(meter, look, ring, _boot)
            # Send Windows only what changed: nothing, one rectangle, or (after
            # a move or a refused frame) everything.
            whole = look_state["stale"] or look_state["at"] != (x, y)
            if whole or renderer.dirty:
                look_state["stale"] = True  # stays set if Windows refuses the call below
                surface.show(frame, x, y, None if whole else renderer.dirty)
                look_state["stale"], look_state["at"] = False, (x, y)
        look_state["look"] = look
        if animating:
            # Aim at fixed moments apart instead of waiting that long after
            # each frame: the small delays of the timer then don't add up.
            next_at = max(next_at + 1 / (60 if morphing else 30), now)
            return max(1, round((next_at - time.monotonic()) * 1000))
        # At rest nothing moves, so nothing is drawn: just look for news. A
        # little more often while a card is out, so it answers the mouse and
        # the keyboard quickly.
        return 25 if card is not None and card.kind != "live" else 50

    def tick() -> None:
        """
        One frame, then book the next one, whatever happened in between.

        Windows refuses the drawing calls now and then while the screen is
        locked, during a UAC prompt, sleep/resume or a display change: they
        raise OSError. Before 2026-12-17 that error left tick() before it
        booked the next frame, so the overlay froze for good until Jarvis
        restarted (AUDIT-2026-12-17 H4). Now that frame is skipped and the
        next one, 50 ms later, tries again. Other errors are real bugs: they
        still stop the overlay loudly (tkinter prints the traceback to the log).
        """
        try:
            delay = draw()
        except OSError as e:
            _glitches.report("frame skipped", e)
            delay = 50
        root.after(delay, tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True, keys: tuple[str, str] = ("", ""), see_through: bool = True) -> None:
    """
    Open the overlay window in its own background thread.
    show_pill: the small capsule while idle. keys: the talk and type keys' names, shown on the buttons.
    see_through: glass (JARVIS_GLASS) or solid.
    """
    glance.set_sink(set_glance)
    threading.Thread(target=_run, args=(show_hud, show_pill, keys, see_through), daemon=True, name="indicator").start()
