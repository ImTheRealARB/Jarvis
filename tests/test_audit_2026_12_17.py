"""
Regression tests for the fixes from the 2026-12-17 audit (AUDIT-2026-12-17.md).
Each test is named after the finding it guards (H2 = high #2, M9 = medium #9...),
so a failure points straight at the audit entry that explains it.

Nothing here touches your real screen, mouse pointer, microphone or accounts:
Windows calls, tkinter and pystray are replaced by small fakes that record
what Jarvis asked them to do.
"""

import ctypes
import os
import queue
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


class _Done(BaseException):
    """Raised by a fake to end an endless loop (BaseException, so `except Exception` can't swallow it)."""


# --- H2: the tray icon's watcher must run after pystray shows the icon ------
class _LoopIcon:
    """
    Acts like pystray.Icon: `visible` stays False until run() has started
    its Windows message loop (which takes a moment), exactly the gap the
    old code lost the race in. The watcher loop ends after 3 visible reads.
    """

    made: list = []

    def __init__(self, *args, **kwargs) -> None:
        self._visible = False
        self.reads = 0
        self.icon = None
        self.menu_rebuilds = 0
        _LoopIcon.made.append(self)

    @property
    def visible(self) -> bool:
        if self._visible:
            self.reads += 1
        return self._visible and self.reads <= 3

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = value

    def update_menu(self) -> None:
        self.menu_rebuilds += 1

    def run(self, setup=None) -> None:
        threading.Event().wait(0.2)  # the message loop starting up
        if setup is not None:
            setup(self)  # pystray calls it (in its own thread) once the loop runs
        else:
            self._visible = True  # pystray's default setup


def test_h2_tray_watcher_runs_once_the_icon_is_up(monkeypatch):
    from jarvis import tray

    _LoopIcon.made = []
    monkeypatch.setattr(tray.pystray, "Icon", _LoopIcon)
    monkeypatch.setattr(tray.time, "sleep", lambda _s: None)
    monkeypatch.setattr(tray, "_get_paused", None)
    tray._run()
    icon = _LoopIcon.made[0]
    assert icon.menu_rebuilds >= 1, "the tray-watch thread quit before the icon was visible"
    assert icon.icon is not None, "the icon colour was never set by the watcher"


def test_h2_tray_knows_the_replying_state(monkeypatch):
    from jarvis import tray
    from jarvis.voice import indicator

    monkeypatch.setattr(tray, "_get_paused", None)
    monkeypatch.setattr(indicator, "get_state", lambda: "replying")
    assert tray.status_line() == "Jarvis is replying"
    assert "replying" in tray._STATE_ICONS


# --- H3: reminders don't need the voice, survive a damaged file, and don't
# --- cancel a Stop that belongs to a conversation -------------------------
class _FakeToast:
    shown: list = []

    def __init__(self, app_id, title, msg) -> None:
        self.msg = msg

    def show(self) -> None:
        _FakeToast.shown.append(self.msg)


@pytest.fixture
def quiet_reminders(monkeypatch, tmp_path):
    """reminders.py with a temp file, a fake toast and fake sounds; records what was played or spoken."""
    from jarvis.tools import reminders
    from jarvis.voice import audio

    played, spoken = [], []
    _FakeToast.shown = []
    monkeypatch.setattr(reminders, "Notification", _FakeToast)
    monkeypatch.setattr(reminders, "_FILE", tmp_path / "reminders.json")
    monkeypatch.setattr(reminders, "_items", None)
    monkeypatch.setattr(audio, "play", lambda samples, *a, **k: played.append(samples))
    monkeypatch.setattr(audio, "speak", lambda text: spoken.append(text))
    return types.SimpleNamespace(module=reminders, audio=audio, played=played, spoken=spoken)


@pytest.mark.parametrize("voice_replies", [False, True])
def test_h3_reminder_speaks_only_with_spoken_replies_on(monkeypatch, quiet_reminders, voice_replies):
    r = quiet_reminders
    monkeypatch.setattr(r.module.config, "VOICE_REPLIES", voice_replies)
    r.module._fire({"kind": "alarm", "message": "Alarm"}, missed=False)
    assert len(_FakeToast.shown) == 1  # the toast always shows
    assert len(r.played) == 2  # the alarm rings twice either way
    assert bool(r.spoken) == voice_replies  # Kokoro only when replies are spoken


@pytest.mark.parametrize("content", ["{not json", '[{"id": 1}]', '{"id": 1}', "\x00\x00\x00"])
def test_h3_damaged_reminders_file_is_kept_aside_not_fatal(quiet_reminders, content):
    r = quiet_reminders
    r.module._FILE.write_text(content, encoding="utf-8")
    assert r.module._load() == []  # the clock keeps running with an empty list
    kept = list(r.module._FILE.parent.glob("reminders.damaged-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == content  # nothing lost
    assert not r.module._FILE.exists()
    assert len(_FakeToast.shown) == 1  # and you are told, not only the log


@pytest.mark.parametrize("state, cleared", [("thinking", False), ("idle", True)])
def test_h3_reminder_leaves_a_conversations_stop_alone(monkeypatch, quiet_reminders, state, cleared):
    from jarvis import stop
    from jarvis.voice import indicator

    r = quiet_reminders
    r.module._FILE.write_text(
        '[{"id": 1, "kind": "timer", "due": "2026-01-01T00:00:00", "message": "Timer", "done": false}]',
        encoding="utf-8",
    )
    # Stop is pressed while the reminder is being announced.
    monkeypatch.setattr(r.module, "_fire", lambda item, missed: stop.stop_everything())

    def one_pass(_seconds):
        raise _Done

    monkeypatch.setattr(r.module, "time", types.SimpleNamespace(sleep=one_pass))
    indicator.set_state(state)
    try:
        with pytest.raises(_Done):
            r.module._loop()
        # "thinking": a conversation is running and its own finally clears the
        # flag; clearing it here would undo your Stop mid-answer.
        assert stop.requested() is not cleared
    finally:
        indicator.set_state("idle")
        stop.clear()


# --- H4: a Windows error skips one frame; it must not kill the thread -------
class _FakeWindow:
    """
    Stands in for pointer._Window. `fail_picture` / `fail_move` say how many
    of those calls raise OSError (-1 = every one), like a locked screen.
    """

    made: list = []

    def __init__(self, title: str, fail_picture: int, fail_move: int) -> None:
        self.title = title
        self.pictures = self.moves = 0
        self.fail_picture, self.fail_move = fail_picture, fail_move
        _FakeWindow.made.append(self)

    def set_picture(self, image, tip, at, alpha) -> None:
        self.pictures += 1
        if self.fail_picture:
            self.fail_picture -= 1 if self.fail_picture > 0 else 0
            raise OSError("CreateDIBSection failed")

    def move(self, at, alpha) -> None:
        self.moves += 1
        if self.fail_move:
            self.fail_move -= 1 if self.fail_move > 0 else 0
            raise OSError("UpdateLayeredWindow failed (screen locked)")

    def show(self) -> None:
        pass

    def hide(self) -> None:
        pass


@pytest.fixture
def fake_pointer(monkeypatch):
    """
    pointer._run with fake windows and an ending: it stops when `until` is set
    (or after 3 s). Set `fail_picture` / `fail_move` before calling _run; they
    apply to the cursor window ("Jarvis pointer").
    """
    from jarvis.voice import pointer

    _FakeWindow.made = []
    until = threading.Event()
    deadline = [0.0]
    settings = types.SimpleNamespace(fail_picture=0, fail_move=0)

    def window(instance, title):
        cursor = title == "Jarvis pointer"
        return _FakeWindow(title, settings.fail_picture if cursor else 0, settings.fail_move if cursor else 0)

    monkeypatch.setattr(pointer, "_register_class", lambda: None)
    monkeypatch.setattr(pointer, "_Window", window)
    if hasattr(pointer, "_glitches"):  # a fresh once-a-minute log per test
        monkeypatch.setattr(pointer, "_glitches", type(pointer._glitches)("pointer"))
    monkeypatch.setattr(pointer, "_monitor_at", lambda x, y: ((0, 0, 1920, 1080), 1.0))
    monkeypatch.setattr(pointer, "render", lambda label, scale, fx=False, fy=False: (Image.new("RGBA", (8, 8)), (4, 4)))
    monkeypatch.setattr(pointer, "_commands", queue.Queue())

    def pump() -> None:
        import time

        if not deadline[0]:
            deadline[0] = time.monotonic() + 3.0
        if until.is_set() or time.monotonic() > deadline[0]:
            raise _Done

    monkeypatch.setattr(pointer, "_pump_messages", pump)
    return types.SimpleNamespace(module=pointer, until=until, settings=settings)


def test_h4_pointer_survives_a_failed_command(fake_pointer):
    p = fake_pointer.module
    first, second = threading.Event(), threading.Event()
    fake_pointer.settings.fail_picture = 1  # the first point's picture can't be made
    p._commands.put(("point", 10, 10, "Save", first))
    p._commands.put(("point", 500, 400, "Save", second))
    threading.Thread(target=lambda: (second.wait(3), fake_pointer.until.set()), daemon=True).start()
    with pytest.raises(_Done):
        p._run()  # old code: the OSError escaped and the pointer thread died
    assert first.is_set(), "a click waiting on the failed point would hang for its full timeout"
    assert second.is_set(), "the next point after the failure never landed"
    cursor = next(w for w in _FakeWindow.made if w.title == "Jarvis pointer")
    assert cursor.pictures == 2


def test_h4_pointer_logs_a_repeating_failure_once(fake_pointer, capsys):
    p = fake_pointer.module
    done = threading.Event()
    fake_pointer.settings.fail_move = -1  # every frame fails, as while the screen is locked
    p._commands.put(("point", 900, 500, "Save", done))
    threading.Thread(target=lambda: (done.wait(3), threading.Event().wait(0.3), fake_pointer.until.set()),
                     daemon=True).start()
    with pytest.raises(_Done):
        p._run()
    assert done.is_set()
    cursor = next(w for w in _FakeWindow.made if w.title == "Jarvis pointer")
    assert cursor.moves > 5  # it kept trying every frame
    assert capsys.readouterr().out.count("[pointer]") == 1  # but said so once, not 120 times a second


def test_h4_pointer_thread_restarts_after_dying(monkeypatch):
    from jarvis import stop
    from jarvis.voice import pointer

    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    ran = threading.Event()
    monkeypatch.setattr(pointer, "_thread", dead)
    monkeypatch.setattr(pointer, "_run", ran.set)
    hides_before = sum(fn is pointer.hide for fn in stop._handlers)
    pointer._ensure_thread()  # old code: RuntimeError("... restart Jarvis") on every later click
    assert ran.wait(2), "no new pointer thread was started"
    assert sum(fn is pointer.hide for fn in stop._handlers) == hides_before  # registered once only


def test_h4_pointer_window_class_can_be_registered_again():
    # A restarted pointer thread registers its window class again; Windows
    # answers "class already exists" (1410), which must not be an error.
    from jarvis.voice import pointer

    errors: list = []

    def twice() -> None:
        try:
            pointer._register_class()
            pointer._register_class()
        except OSError as e:
            errors.append(e)

    worker = threading.Thread(target=twice)  # its own thread: DPI awareness is set per thread
    worker.start()
    worker.join()
    assert not errors


class _FakeFn:
    """A fake Windows function: accepts argtypes/restype and returns 0 when called."""

    def __call__(self, *args):
        return 0


class _FakeDll:
    def __getattr__(self, name):
        fn = _FakeFn()
        setattr(self, name, fn)
        return fn


class _FakeWidget:
    """Any tkinter widget: every method is a no-op that returns 0."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __getattr__(self, name):
        return lambda *a, **k: 0


class _FakeRoot(_FakeWidget):
    """tk.Tk: collects after() callbacks; mainloop() runs up to `ticks` of them."""

    ticks = 20

    def __init__(self, *args, **kwargs) -> None:
        self.pending: list = []

    def after(self, _ms, fn) -> None:
        self.pending.append(fn)

    def mainloop(self) -> None:
        for _ in range(self.ticks):
            if not self.pending:
                return
            self.pending.pop(0)()


class _FakeSurface:
    """Stands in for indicator._LayeredSurface: counts frames; can fail on chosen calls."""

    def __init__(self, hwnd) -> None:
        self.shows = 0
        self.fail_shows: set | str = set()  # call numbers that fail, or "all after the first"
        self.fail_capture = False
        _FakeSurface.made = self

    def show(self, frame, x, y) -> None:
        self.shows += 1
        every_frame = self.fail_shows == "all" and self.shows > 1  # the blank at startup still works
        if every_frame or (isinstance(self.fail_shows, set) and self.shows in self.fail_shows):
            raise OSError("UpdateLayeredWindow failed (screen locked)")

    def capture_behind(self, x, y):
        if self.fail_capture:
            raise OSError("BitBlt failed (secure desktop)")
        import numpy as np

        from jarvis.voice import indicator

        return np.zeros((indicator._CH, indicator._CW, 3), np.uint8)  # what the real one returns


@pytest.fixture
def fake_overlay(monkeypatch):
    """indicator._run with fake tkinter, fake user32 and a fake layered surface."""
    from jarvis.voice import indicator

    settings = types.SimpleNamespace(fail_shows=set(), fail_capture=False)

    def surface(hwnd):
        s = _FakeSurface(hwnd)
        s.fail_shows, s.fail_capture = settings.fail_shows, settings.fail_capture
        return s

    monkeypatch.setitem(sys.modules, "tkinter", types.SimpleNamespace(Tk=_FakeRoot, Toplevel=_FakeWidget,
                                                                      Entry=_FakeWidget))
    monkeypatch.setattr(ctypes.windll, "user32", _FakeDll(), raising=False)
    monkeypatch.setattr(ctypes.windll, "shcore", _FakeDll(), raising=False)
    monkeypatch.setattr(ctypes.windll, "winmm", _FakeDll(), raising=False)
    monkeypatch.setattr(indicator, "_LayeredSurface", surface)
    monkeypatch.setattr(indicator, "_active_work_area", lambda: (0, 0, 1920, 1040))
    monkeypatch.setattr(indicator, "_load_orb_pos", lambda: None)
    if hasattr(indicator, "_glitches"):  # a fresh once-a-minute log per test
        monkeypatch.setattr(indicator, "_glitches", type(indicator._glitches)("hud"))
    indicator._typing_requested.clear()
    yield types.SimpleNamespace(module=indicator, settings=settings)
    indicator.set_state("idle")


def test_h4_overlay_keeps_drawing_after_a_failed_frame(fake_overlay):
    fake_overlay.settings.fail_shows = {2}  # 1 = the blank at startup, 2 = the first real frame
    fake_overlay.module._run(show_hud=True, show_idle_orb=True)  # old code: the OSError escaped
    assert _FakeSurface.made.shows >= 3, "the overlay stopped drawing after one failed frame"


def test_h4_overlay_survives_a_failed_glass_capture(fake_overlay):
    fake_overlay.settings.fail_capture = True  # every capture fails
    fake_overlay.module.set_state("thinking")  # the pill is out, so the glass is captured
    fake_overlay.module._run(show_hud=True, show_idle_orb=True)
    assert _FakeSurface.made.shows >= 10


def test_h4_overlay_logs_a_repeating_failure_once(fake_overlay, capsys):
    fake_overlay.settings.fail_shows = "all"
    fake_overlay.module.set_state("thinking")  # animating: it tries every frame
    fake_overlay.module._run(show_hud=True, show_idle_orb=True)
    assert _FakeSurface.made.shows >= 10
    assert capsys.readouterr().out.count("[hud]") == 1


# --- H5: JARVIS_ENV_FILE chooses (or turns off) the settings file -----------
def _config_in(folder: Path, env_extra: dict) -> subprocess.CompletedProcess:
    """Import a copy of jarvis/config.py whose project folder is `folder` (it has its own .env)."""
    (folder / "jarvis").mkdir()
    (folder / "jarvis" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "jarvis" / "config.py").write_text((ROOT / "jarvis" / "config.py").read_text(encoding="utf-8"),
                                                 encoding="utf-8")
    (folder / ".env").write_text("OPENCODE_GO_API_KEY=from-dotenv\nJARVIS_OWNER_NAME=FromDotenv\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("OPENCODE_GO_API_KEY", "JARVIS_OWNER_NAME")}
    env.update(env_extra, PYTHONPATH=str(folder))
    return subprocess.run([sys.executable, "-c", "import jarvis.config as c; print(c.OPENCODE_GO_API_KEY)"],
                          cwd=folder, env=env, capture_output=True, text=True, timeout=30)


def test_h5_empty_env_file_setting_reads_no_settings_file(tmp_path):
    done = _config_in(tmp_path, {"JARVIS_ENV_FILE": ""})
    assert done.returncode != 0, "the project's .env was loaded although JARVIS_ENV_FILE was empty"
    assert "Missing required setting OPENCODE_GO_API_KEY" in done.stderr


def test_h5_env_file_setting_loads_only_that_file(tmp_path):
    other = tmp_path / "other.env"
    other.write_text("OPENCODE_GO_API_KEY=from-other\nJARVIS_OWNER_NAME=Other\n", encoding="utf-8")
    done = _config_in(tmp_path, {"JARVIS_ENV_FILE": str(other)})
    assert done.stdout.strip() == "from-other", done.stderr


# --- M9: a half-done pointer swap is undone; release restores every pointer --
_NORMAL, _IBEAM, _HAND = 32512, 32513, 32649


class _FakeCursors:
    """
    Stands in for user32's cursor calls. Each system pointer slot shows a
    "look" ("yours" or "cyan"); handles are numbers mapped to looks.
    `fail` = {(call_number_of_SetSystemCursor)}: those calls return 0 (failure).
    """

    def __init__(self) -> None:
        self.looks = {_NORMAL: "yours", _IBEAM: "yours", _HAND: "yours"}
        self.handles = {999: "cyan"}  # 999 = Jarvis's cyan master cursor
        self.next = 1000
        self.calls = 0
        self.fail: set = set()

    def GetSystemMetrics(self, _index):
        return 32

    def LoadCursorW(self, _instance, which):
        handle = self._new(self.looks[which.value])
        return handle

    def CopyIcon(self, handle):
        return self._new(self.handles[handle])

    def SetSystemCursor(self, handle, which):
        self.calls += 1
        if self.calls in self.fail:
            return 0
        self.looks[which] = self.handles[handle]
        return 1

    def _new(self, look: str) -> int:
        self.next += 1
        self.handles[self.next] = look
        return self.next


@pytest.fixture
def fake_cursors(monkeypatch):
    from jarvis.voice import jarvis_cursor

    fake = _FakeCursors()
    resets: list = []
    monkeypatch.setattr(jarvis_cursor, "_u32", fake)
    monkeypatch.setattr(jarvis_cursor, "_make_cursor", lambda size: 999)
    monkeypatch.setattr(jarvis_cursor, "_master", None)
    monkeypatch.setattr(jarvis_cursor, "_claimed", False)
    monkeypatch.setattr(jarvis_cursor, "_saved", {})
    monkeypatch.setattr(jarvis_cursor.config, "CURSOR_TINT", True)
    monkeypatch.setattr(jarvis_cursor, "reset_after_crash", lambda: resets.append(True))
    return types.SimpleNamespace(module=jarvis_cursor, fake=fake, resets=resets)


def test_m9_failed_claim_puts_your_pointers_back(fake_cursors):
    c, fake = fake_cursors.module, fake_cursors.fake
    fake.fail = {2}  # the I-beam swap fails after the arrow already turned cyan
    with pytest.raises(OSError):
        c.claim()
    assert fake.looks == {_NORMAL: "yours", _IBEAM: "yours", _HAND: "yours"}
    assert not c._claimed and not c._saved


def test_m9_release_restores_every_pointer_even_if_one_fails(fake_cursors):
    c, fake = fake_cursors.module, fake_cursors.fake
    c.claim()
    assert set(fake.looks.values()) == {"cyan"}
    fake.fail = {fake.calls + 1}  # putting back the first pointer fails
    c.release()  # old code raised here, inside brain.ask's finally, leaving two pointers cyan
    assert fake.looks[_IBEAM] == "yours" and fake.looks[_HAND] == "yours"
    assert fake_cursors.resets == [True]  # the full scheme reload repairs the one that failed
    assert not c._claimed and not c._saved


# --- M11: a missing named microphone is a recoverable error, not an exit ----
def test_m11_missing_named_mic_raises_runtime_error(monkeypatch):
    listener = pytest.importorskip("jarvis.voice.listener")

    lis = object.__new__(listener.Listener)
    monkeypatch.setattr(listener.config, "MIC_DEVICE", "Blue Yeti")
    monkeypatch.setattr(listener.sd, "query_devices", lambda: [{"name": "Laptop Mic", "max_input_channels": 1}])
    # SystemExit is not an Exception, so the listener's recovery code never saw
    # it and unplugging the mic ended Jarvis. RuntimeError is caught and retried.
    with pytest.raises(RuntimeError, match="Blue Yeti"):
        lis._mic_device()
