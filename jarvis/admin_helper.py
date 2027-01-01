"""
admin_helper.py: the small program that acts on administrator windows for Jarvis.

Jarvis starts it (admin.py) and Windows asks you first. It connects back to the
Jarvis that started it, does the few things listed in DOES, one at a time, and
ends when that Jarvis ends. It decides nothing: what may be clicked or run, and
what needs your yes, was settled in Jarvis before the order got here.

It uses uia.py and clicking's mouse code as they are. It never imports
jarvis.config, so your keys from .env are never loaded into an administrator's
program.
"""

import ctypes
import itertools
import json
import sys
import traceback
import types
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # started as a file, not as part of the package
# jarvis/tools/__init__.py loads every tool and your settings. An empty stand-in
# for it lets us load the two files we need and nothing else.
_tools = types.ModuleType("jarvis.tools")
_tools.__path__ = [str(_HERE / "tools")]
sys.modules["jarvis.tools"] = _tools

from jarvis import admin, hands  # noqa: E402  (the lines above have to come first)
from jarvis.tools import script_runner, uia  # noqa: E402

_windows: dict[int, uia.Window] = {}  # the last few windows read: their live controls can't leave this process
_numbers = itertools.count(1)
_jobs: dict[int, script_runner.Job] = {}
_user32 = ctypes.WinDLL("user32", use_last_error=True)


def hello() -> dict:
    return {"elevated": admin._we_are}


def read() -> dict:
    """The front window's controls. Jarvis gets names and boxes, and (read, place in the list) to act on one."""
    window = uia.read_front_window()
    number = next(_numbers)
    _windows[number] = window
    for old in [n for n in _windows if n <= number - 4]:
        del _windows[old]
    return {"read": number, "title": window.title, "box": window.box, "hwnd": window.hwnd,
            "controls": [[c.name, c.kind, c.box, c.tier, c.state] for c in window.controls]}


def _control(read: int, place: int) -> tuple[uia.Control, uia.Window]:
    if read not in _windows:
        raise RuntimeError("that control list is too old; read the window again")
    window = _windows[read]
    return window.controls[place], window


def still_there(read: int, place: int) -> bool:
    return read in _windows and uia.still_there(*_control(read, place))


def act(read: int, place: int, want: str | None) -> str | None:
    return uia.act(_control(read, place)[0], want)


def window(hwnd: int, call: str, numbers: list) -> bool:
    """Move, resize or close one window. Only these calls."""
    if call not in ("ShowWindow", "SetWindowPos", "PostMessageW"):
        raise ValueError(f"not a window call: {call}")
    return bool(getattr(_user32, call)(ctypes.c_void_p(hwnd), *(ctypes.c_ssize_t(n) for n in numbers)))


def run(script: str, allow: str, folder: str) -> int:
    job = script_runner.Job(script, allow, folder)
    number = next(_numbers)
    _jobs[number] = job
    return number


def output(job: int) -> dict:
    """What a script printed so far, and whether it is done."""
    text, done = _jobs[job].output()
    if done:
        del _jobs[job]
    return {"text": text, "done": done}


def end(job: int) -> None:
    if job in _jobs:
        _jobs.pop(job).kill()


DOES = {
    "hello": hello, "read": read, "still_there": still_there, "act": act, "window": window,
    "mouse": hands.click, "keys": hands.keys, "focused_box": uia.focused_box, "focus_is_password": uia.focus_is_password,
    "run": run, "output": output, "end": end,
}


def main(pipe: str, key: str) -> None:
    from multiprocessing.connection import Client

    line = Client(pipe, family="AF_PIPE", authkey=bytes.fromhex(key))
    try:
        while True:
            what, inputs = json.loads(line.recv_bytes())
            try:
                answer = {"ok": DOES[what](**inputs)}
            except Exception as e:  # goes back to Jarvis, which tells the model what went wrong
                answer = {"error": f"{type(e).__name__}: {e}"}
            line.send_bytes(json.dumps(answer).encode())
    except (EOFError, OSError):
        pass  # Jarvis has gone (or hung up): so do we
    finally:
        for job in list(_jobs.values()):
            job.kill()


if __name__ == "__main__":
    # pythonw has nowhere to print to, so an error in here would vanish.
    log = Path(__file__).resolve().parent.parent / "data" / "admin.log"
    log.parent.mkdir(exist_ok=True)
    sys.stdout = sys.stderr = open(log, "w", encoding="utf-8", buffering=1)  # noqa: SIM115  (open until the process ends)
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None
