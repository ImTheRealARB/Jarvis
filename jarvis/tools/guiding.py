"""
guiding.py: the guide tool. "How do I insert a table?" makes Jarvis teach
you instead of doing it: the amber cursor points at the next thing to
click, Jarvis says one short line ("Click Insert, top left."), and waits
for YOU to click. Then it looks again and gives the next step, until the
goal is done.

One step, in order:
  1. READ   the control list of the window in front (tools/uia.py, ~0.1 s).
  2. PLAN   the brain's text model gets the goal, the steps so far, what you
            just did, and that list. It answers with JSON: the line to say,
            plus which control to point at (or something to find by sight,
            or nothing to point at, or "done"). ~1-2 s.
  3. SHOW   the cursor flies there (voice/pointer.py) and the line is
            spoken (jarvis/narrate.py lets a tool speak mid-request).
  4. WAIT   for your next move: a left click anywhere, Enter, or a different
            window coming to the front. Jarvis never clicks in guide mode.

It ends when the model says the goal is done, after MAX_STEPS steps, after
WAIT_SECONDS with no move from you, or when you say "stop" or tap the
hotkey (both press the brake in stop.py, which this loop checks).

How a click is noticed: a low-level mouse hook (Windows tells us about
every click anywhere), switched on only while waiting for you. See
mouse_clicks() for why a hook and not a timer.
"""

import ctypes
import json
import queue
import re
import threading
import time
import uuid
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass, field

from _ctypes import COMError

from jarvis import config, narrate, stop
from jarvis.llm import client as _client
from jarvis.tools import pointing, uia
from jarvis.tools.schema import tool
from jarvis.voice import pointer

MAX_STEPS = 15  # safety limit, from the roadmap
WAIT_SECONDS = 120  # no click for this long: you've wandered off, so the guide ends
SETTLE_SECONDS = 0.7  # after your click, let menus open and pages change before reading again
_POLL = 0.03
_SIGHT_BOX = 30  # half-size of the box around a spot found by sight (no control box there)
_SESSION = str(uuid.uuid4())  # OpenCode Go rejects requests without a session header


# --- pure helpers (tested in tests/test_guiding.py) ---------------------------
@dataclass
class Step:
    say: str  # the one line spoken for this step
    control: int | None = None  # 1-based number on the control list, or None
    look_for: str | None = None  # find this on a screenshot instead
    done: bool = False  # the goal is reached; `say` is the closing line
    progress: str = field(default="", compare=False)  # the model's note on what's done and left (for the log)


def parse_step(reply: str, count: int) -> Step:
    """The planner's JSON reply as a Step. Raises on anything malformed (no silent guessing)."""
    found = re.search(r"\{.*\}", reply or "", re.S)
    if found is None:
        raise RuntimeError(f"the guide model didn't answer with JSON: {reply!r}")
    data = json.loads(found.group())
    say = str(data.get("say") or "").strip()
    if not say:
        raise RuntimeError(f"the guide model gave no line to say: {reply!r}")
    progress = str(data.get("progress") or "")
    if data.get("done"):
        return Step(say, done=True, progress=progress)
    control = data.get("control")
    if control not in (None, 0):
        if not isinstance(control, int) or not 1 <= control <= count:
            raise RuntimeError(f"the guide model picked control {control!r}, but the list has {count}")
        return Step(say, control=control, progress=progress)
    look_for = str(data.get("look_for") or "").strip()
    return Step(say, look_for=look_for or None, progress=progress)


def inside(point: tuple[int, int], box: tuple[int, int, int, int], margin: int = 6) -> bool:
    """Is the point in the box (with a few pixels of slack for a click on the edge)?"""
    x, y = point
    left, top, right, bottom = box
    return left - margin <= x <= right + margin and top - margin <= y <= bottom + margin


@dataclass
class Target:
    """What the cursor points at for one step."""
    x: int
    y: int
    label: str  # text beside the cursor
    name: str  # for the model's "the user clicked ..." line
    box: tuple[int, int, int, int]  # a click in here counts as clicking it


def describe(move: tuple, target: Target | None) -> str:
    """What you just did, in words for the planner."""
    kind = move[0]
    if kind == "click":
        if target is not None and inside(move[1], target.box):
            return f"clicked '{target.name}', as asked"
        return "clicked somewhere else on the screen (not the thing pointed at)"
    if kind == "enter":
        return "pressed Enter"
    if kind == "window":
        return f"switched to the window '{move[1]}'"
    raise ValueError(f"unknown move {move!r}")


# --- reading your clicks ------------------------------------------------------------
_WH_MOUSE_LL = 14
_WM_LBUTTONDOWN, _WM_LBUTTONUP, _WM_QUIT = 0x0201, 0x0202, 0x0012
_VK_RETURN = 0x0D


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("pt", wintypes.POINT), ("mouseData", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


# LRESULT CALLBACK LowLevelMouseProc(int nCode, WPARAM wParam, LPARAM lParam)
_HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copy: see CLAUDE.md, "ctypes rule"
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
_user32.SetWindowsHookExW.restype = ctypes.c_void_p
_user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
_user32.CallNextHookEx.restype = ctypes.c_ssize_t
_user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
_user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
_user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetForegroundWindow.restype = wintypes.HWND
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE


@contextmanager
def mouse_clicks():
    """
    While inside this block, every left-button press and release anywhere on
    screen lands in the yielded queue as ("down", (x, y)) or ("up", (x, y)),
    in real screen pixels (the same units as the control boxes).

    Why a hook and not checking the button every 30 ms: a tap on a touchpad
    (or a click sent by a program) can be over in a few milliseconds, between
    two checks. A low-level hook is told about every click, however short.
    It runs only while the guide waits for you, never while a model is being
    asked: a hook slows every mouse move a little if Python is busy.
    Screen marks (marking.py) also use it, for at most 8 s while they show;
    that overlaps Jarvis speaking, but speech and model replies mostly wait
    on the network and the sound card, which leaves Python free to answer.
    """
    events: queue.Queue = queue.Queue()
    ready = threading.Event()
    state: dict = {}

    def hook(n_code, w_param, l_param):
        # Runs inside Windows' mouse handling: do almost nothing, return fast.
        if n_code == 0 and w_param in (_WM_LBUTTONDOWN, _WM_LBUTTONUP):
            info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
            events.put(("down" if w_param == _WM_LBUTTONDOWN else "up", (info.pt.x, info.pt.y)))
        return _user32.CallNextHookEx(None, n_code, w_param, l_param)

    proc = _HOOKPROC(hook)  # must stay referenced while the hook is in, or ctypes frees it

    def run() -> None:
        msg = wintypes.MSG()
        _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # gives this thread a message queue
        state["thread"] = _kernel32.GetCurrentThreadId()
        state["handle"] = _user32.SetWindowsHookExW(_WH_MOUSE_LL, proc, _kernel32.GetModuleHandleW(None), 0)
        state["error"] = ctypes.get_last_error()
        ready.set()
        if not state["handle"]:
            return
        # A hook only runs while its thread is waiting for messages; WM_QUIT ends the wait.
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass
        _user32.UnhookWindowsHookEx(state["handle"])

    thread = threading.Thread(target=run, daemon=True, name="guide-mouse")
    thread.start()
    if not ready.wait(5) or not state["handle"]:
        raise OSError(f"couldn't watch the mouse (Windows error {state.get('error')})")
    try:
        yield events
    finally:
        _user32.PostThreadMessageW(state["thread"], _WM_QUIT, 0, 0)
        thread.join(2)


def wait_for_move(timeout: float) -> tuple | None:
    """
    Block until you do something: ("click", (x, y)), ("enter",), or
    ("window", title). None after `timeout` seconds or when stop is pressed
    (the caller checks stop.requested() to tell those apart).
    A click counts when the button comes back up, at the spot it went down.
    Enter is checked every 30 ms: a key press lasts far longer than that.
    """
    with mouse_clicks() as clicks:
        front = _user32.GetForegroundWindow()
        enter_was = bool(_user32.GetAsyncKeyState(_VK_RETURN) & 0x8000)  # top bit = down right now
        pressed_at = None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not stop.requested():
            try:
                kind, spot = clicks.get(timeout=_POLL)
            except queue.Empty:
                kind = None
            if kind == "down":
                pressed_at = spot
            elif kind == "up" and pressed_at is not None:
                return ("click", pressed_at)
            enter = bool(_user32.GetAsyncKeyState(_VK_RETURN) & 0x8000)
            if enter_was and not enter:
                return ("enter",)
            enter_was = enter
            if pressed_at is None and _user32.GetForegroundWindow() != front:
                return ("window", _front_title())
        return None


def _front_title() -> str:
    from jarvis.tools.screen import front_window_title  # light import, kept local like brain does

    return front_window_title()


# --- one step -----------------------------------------------------------------------
def _read_window() -> uia.Window | None:
    try:
        return uia.read_front_window()
    except (COMError, OSError, RuntimeError, TimeoutError) as e:
        # Expected for some windows (admin apps refuse UIA): plan without a list, find by sight.
        print(f"[guide] couldn't read the window's controls ({e}); planning without them")
        return None


def _plan(goal: str, history: list[str], window: uia.Window | None) -> Step:
    """Ask the brain's text model for the next step. history: one line per step, what was said and done."""
    steps = "\n".join(f"{n}. {line}" for n, line in enumerate(history, 1)) or "(none yet: this is the first step)"
    if window is not None and window.controls:
        screen = (f"Window in front: {window.title}\n"
                  f"Controls (number. name [kind] where in the window):\n{uia.format_list(window)}")
        count = len(window.controls)
    else:
        title = window.title if window is not None else _front_title()
        screen = f"Window in front: {title}\n(Its controls can't be read; use look_for to point at things.)"
        count = 0
    prompt = (
        f"You are guiding {config.OWNER_NAME} through a task on their Windows screen, one step at a time. "
        "They do every click themselves; you point at the next thing and say one short line.\n"
        f"Goal: {goal}\n"
        f"Steps so far (what you said; what they did):\n{steps}\n"
        f"{screen}\n\n"
        "Reply with only JSON, one of:\n"
        '{"progress": "...", "say": "...", "control": N}  point at control N from the list\n'
        '{"progress": "...", "say": "...", "look_for": "..."}  on screen but not on the list: describe it to find by sight\n'
        '{"progress": "...", "say": "..."}  nothing to point at (e.g. "Type the name, then press Enter.")\n'
        '{"progress": "...", "say": "...", "done": true}  the goal is reached (or can\'t be reached here: say why)\n'
        "progress: first, in a few words, what the screen shows now (read its text), what is done "
        "and what is left. Then choose the one next action from that.\n"
        "say: under 12 words, one action, where it is in plain words ('top left'), never numbers "
        "or coordinates. If they clicked somewhere else, give the right next step from the screen as it is now."
    )
    extra = {"reasoning_effort": config.REASONING_EFFORT} if config.REASONING_EFFORT else {}
    reply = _client.chat.completions.create(
        model=config.JARVIS_MODEL,
        max_tokens=600,  # room for any thinking before the short JSON
        messages=[{"role": "user", "content": prompt}],
        extra_headers={"x-opencode-session": _SESSION},
        **extra,
    )
    return parse_step(reply.choices[0].message.content or "", count)


def _locate(step: Step, window: uia.Window | None) -> Target | None:
    """Where to point for this step, or None (nothing to point at, or not found by sight)."""
    if step.control is not None:
        control = window.controls[step.control - 1]
        x, y = control.centre
        return Target(x, y, pointing.short_label(control.name), control.name, control.box)
    if step.look_for:
        spot = pointing.find_by_sight(step.look_for)
        if spot is None:
            print(f"[guide] {step.look_for!r}: not found by sight")
            return None
        x, y = spot
        return Target(x, y, pointing.short_label(step.look_for), step.look_for,
                      (x - _SIGHT_BOX, y - _SIGHT_BOX, x + _SIGHT_BOX, y + _SIGHT_BOX))
    return None


# --- the tool -----------------------------------------------------------------------
_STOPPED = "Guide stopped: the user pressed stop. Say nothing more."


def guide(goal: str) -> str:
    said: list[str] = []  # the lines spoken, one per step
    history: list[str] = []  # the same steps for the planner, each with what you did
    last_target: Target | None = None
    for _ in range(MAX_STEPS):
        if stop.requested():
            return _STOPPED
        started = time.monotonic()
        window = _read_window()
        step = _plan(goal, history, window)
        print(f"[guide] model's progress note: {step.progress!r}")
        if stop.requested():
            return _STOPPED
        if step.done:
            narrate.say(step.say)
            print(f"[guide] done after {len(said)} steps")
            return (f"Guide finished after {len(said)} steps; its last line, already spoken, was: "
                    f"'{step.say}'. Reply with a few words at most, or nothing.")
        target = _locate(step, window)
        # The same thing again (you clicked elsewhere, or the screen hadn't
        # changed yet): keep pointing, but don't repeat the line.
        repeat = target is not None and last_target is not None and target.box == last_target.box
        if not repeat:
            narrate.say(step.say)
            said.append(step.say)
            history.append(f"You said '{step.say}'")
        if target is not None:
            pointer.point(target.x, target.y, target.label)
        else:
            pointer.release()  # nothing to point at: let the old cursor fade
        last_target = target
        print(f"[guide] step {len(said)}: {step.say!r} -> "
              f"{target.name if target else 'nothing'} ({time.monotonic() - started:.1f}s)")

        move = wait_for_move(WAIT_SECONDS)
        if stop.requested():
            return _STOPPED
        if move is None:  # you wandered off
            narrate.say("I'll stop here. Ask me again when you're ready.")
            return (f"Guide ended: no click for {WAIT_SECONDS} s after step {len(said)} "
                    "(already told the user). Say nothing more.")
        last_move = describe(move, target)
        history[-1] += f"; they {last_move}"  # never empty here: the first step is always spoken
        print(f"[guide] you {last_move}")
        time.sleep(SETTLE_SECONDS)
    narrate.say("That's a lot of steps. Let's stop here; ask me again from where you are.")
    return f"Guide stopped at its {MAX_STEPS}-step limit (already told the user). Say nothing more."


TOOLS = [
    (
        tool(
            "guide",
            "Teach the user to do something themselves, step by step: use it for 'how do I...', "
            "'walk me through...', 'teach me to...', 'show me how to...'. Each step an amber cursor points "
            "at the next thing and a short line is spoken; it waits for the user's own click, then gives "
            "the next step, until the goal is done. The user does every click; nothing is clicked for them. "
            "Call it straight away (it reads the screen itself, so never call look_at_screen first). "
            "For where one thing is, use point_at; when the user wants it done for them, act with click.",
            {
                "goal": {
                    "type": "string",
                    "description": "What the user wants to learn to do, in plain words, e.g. 'insert a table in Word'",
                },
            },
            ["goal"],
        ),
        guide,
    ),
]
