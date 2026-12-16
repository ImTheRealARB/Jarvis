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


# ============================ Batch 2 ======================================
import ast  # noqa: E402
import http.server  # noqa: E402
import json  # noqa: E402
import socketserver  # noqa: E402
import time  # noqa: E402


class _Server:
    """
    A tiny local HTTP server on 127.0.0.1 (no internet). `routes` maps a path
    to (status, headers, body); `connections` counts TCP connections, so a
    test can tell whether a connection was reused.
    """

    def __init__(self, routes: dict) -> None:
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, like real sites

            def setup(self):
                server.connections += 1
                super().setup()

            def do_GET(self):
                server.paths.append(self.path)
                path = self.path.split("?")[0]
                status, headers, body = routes.get(path, (404, {}, b"not here"))
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.connections, self.paths = 0, []
        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


_PAGE = (
    '..."videoRenderer":{"videoId":"dQw4w9WgXcQ","thumbnail":{"thumbnails":[]},'
    '"title":{"runs":[{"text":"Rick \\"Astley\\" - Never Gonna Give You Up"}]}...'
).encode()


# --- M1: play_youtube follows YouTube's own redirects and reads quoted titles --
def test_m1_title_with_escaped_quotes_is_read_whole():
    from jarvis.tools import desktop

    match = desktop._YT_RESULT.search(_PAGE.decode())
    # Old pattern stopped at the first \" and json.loads then crashed ("Unterminated string").
    assert json.loads(f'"{match.group(2)}"') == 'Rick "Astley" - Never Gonna Give You Up'


@pytest.fixture
def youtube(monkeypatch):
    """play_youtube against a local fake YouTube; records what it would open."""
    from jarvis.tools import desktop

    # Without the setting the old code would search the real YouTube: refuse that here.
    assert hasattr(desktop, "_YT_SEARCH_URL"), "play_youtube's search URL is not configurable (old code)"
    opened: list = []
    monkeypatch.setattr(desktop, "open_website", lambda url, *a, **k: opened.append(url) or "opened")
    servers: list = []

    def serve(routes):
        server = _Server(routes)
        servers.append(server)
        monkeypatch.setattr(desktop, "_YT_SEARCH_URL", server.url + "/results")
        return server

    yield types.SimpleNamespace(module=desktop, opened=opened, serve=serve)
    for s in servers:
        s.close()


def test_m1_redirect_within_results_is_followed(youtube):
    youtube.serve({
        # YouTube sometimes answers a rapid repeat search with a 302 to the same page.
        "/results": (200, {"Content-Type": "text/html; charset=utf-8"}, _PAGE),
        "/first": (302, {"Location": "/results?search_query=rick&persist=1"}, b""),
    })
    youtube.module._YT_SEARCH_URL = youtube.module._YT_SEARCH_URL.replace("/results", "/first")
    # (the server's /first stands in for /results answering 302 the first time)
    result = youtube.module.play_youtube("rick")
    assert youtube.opened == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert "Rick \"Astley\"" in result


def test_m1_redirect_off_the_results_page_fails_loudly(youtube):
    youtube.serve({
        "/results": (302, {"Location": "/consent?continue=x"}, b""),
        "/consent": (200, {"Content-Type": "text/html"}, b"<html>Before you continue</html>"),
    })
    with pytest.raises(RuntimeError, match="consent"):
        youtube.module.play_youtube("rick")
    assert youtube.opened == []  # never opens a guess


# --- M2: nothing slow on the way to "ready" -----------------------------------
def _child(code: str) -> str:
    env = {k: v for k, v in os.environ.items()}
    env.update(OPENCODE_GO_API_KEY="test", JARVIS_OWNER_NAME="Test", JARVIS_ENV_FILE="", PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]  # the last line: imports may print their own lines first


def test_m2_importing_desktop_starts_no_powershell():
    out = _child(
        "import subprocess, time\n"
        "calls = []\n"
        "subprocess.run = lambda *a, **k: calls.append(a) or subprocess.CompletedProcess(a, 0, '', '')\n"
        "import jarvis.tools.desktop\n"
        "time.sleep(0.5)\n"
        "print(len(calls))\n"
    )
    assert out == "0", "Get-StartApps (PowerShell, ~2.6 s) ran during the import, competing with the start"


def test_m2_app_list_loads_once_on_demand(monkeypatch):
    from jarvis.tools import desktop

    loads: list = []

    def fake_load():
        loads.append(1)
        desktop._apps_ready.set()

    monkeypatch.setattr(desktop, "_load_apps", fake_load)
    monkeypatch.setattr(desktop, "_apps", {})
    monkeypatch.setattr(desktop, "_apps_ready", threading.Event())
    monkeypatch.setattr(desktop, "_apps_started", False)
    assert "No app called" in desktop.open_app("calculator")  # called before main.py started the load
    desktop.start_loading_apps()  # main.py's call after "ready": no second PowerShell
    time.sleep(0.2)
    assert loads == [1]


def test_m2_helpers_after_ready_do_the_slow_startup_jobs():
    # Every call to the two slow jobs (PowerShell's app list ~2.6 s, the cursor
    # scheme reload ~1.7 s) must sit inside _start_helpers, which runs after "ready".
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    helpers = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_start_helpers")
    inside = range(helpers.lineno, helpers.end_lineno + 1)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in ("start_loading_apps", "reset_after_crash")]
    assert {c.func.attr for c in calls} == {"start_loading_apps", "reset_after_crash"}
    assert all(c.lineno in inside for c in calls), "a slow startup job still runs before 'ready'"


@pytest.fixture
def fresh_whisper(monkeypatch):
    from jarvis.voice import whisper

    monkeypatch.setattr(whisper, "_loaded", {})
    monkeypatch.setattr(whisper, "_done", threading.Event())
    monkeypatch.setattr(whisper, "load", lambda: "model")
    return whisper


def test_m2_whisper_is_ready_before_its_warm_up(monkeypatch, fresh_whisper):
    w = fresh_whisper
    release = threading.Event()
    monkeypatch.setattr(w, "warm", lambda model: release.wait(5))
    threading.Thread(target=w._run, daemon=True).start()
    try:
        assert w._done.wait(2), "'ready' waited for the warm-up transcription (0.3-4.2 s)"
        assert w.get() == "model"
    finally:
        release.set()


def test_m2_failed_warm_up_is_logged_not_fatal(monkeypatch, fresh_whisper, capsys):
    w = fresh_whisper

    def broken(model):
        raise RuntimeError("CUDA busy")

    monkeypatch.setattr(w, "warm", broken)
    w._run()
    time.sleep(0.3)  # the warm-up runs in its own thread
    assert w.get() == "model"
    assert "CUDA busy" in capsys.readouterr().out


# --- M5: one shared connection pool, no `requests` at startup -----------------
def test_m5_startup_modules_do_not_import_requests():
    out = _child(
        "import sys\n"
        "import jarvis.tools.web, jarvis.tools.info, jarvis.voice.listener\n"
        "print('requests' in sys.modules)\n"
    )
    assert out == "False", "requests (+~77 modules) is still imported at startup"


def test_m5_read_webpage_reuses_one_connection_across_threads():
    from jarvis.tools import web

    page = "<html><head><title>Café</title></head><body><main>" + "naïve text " * 60 + "</main></body></html>"
    server = _Server({"/page": (200, {"Content-Type": "text/html; charset=utf-8"}, page.encode())})
    try:
        results: list = []
        for _ in range(3):  # brain runs every tool call in a new thread
            t = threading.Thread(target=lambda: results.append(web.read_webpage(server.url + "/page")))
            t.start()
            t.join()
        assert all(r.startswith("Café\n") and "naïve text" in r for r in results)
        assert server.connections == 1, f"{server.connections} connections for 3 calls: nothing was reused"
    finally:
        server.close()


def test_m5_read_webpage_still_refuses_binary_and_errors():
    from jarvis.tools import web

    server = _Server({"/pdf": (200, {"Content-Type": "application/pdf"}, b"%PDF")})
    try:
        assert "not readable web text" in web.read_webpage(server.url + "/pdf")
        with pytest.raises(RuntimeError, match="404"):
            web.read_webpage(server.url + "/missing")
    finally:
        server.close()


def test_m5_market_quote_through_the_shared_pool(monkeypatch):
    from jarvis.tools import info

    chart = {"chart": {"result": [{"meta": {"regularMarketPrice": 110.0},
                                   "indicators": {"quote": [{"close": [100.0, 105.0, None, 100.0, 110.0]}]}}]}}
    server = _Server({"/v8/finance/chart/%5ENSEI": (200, {"Content-Type": "application/json"},
                                                   json.dumps(chart).encode())})
    try:
        monkeypatch.setattr(info, "_YAHOO_URL", server.url + "/v8/finance/chart/")
        assert info.get_market("nifty") == "nifty (^NSEI): 110.00, up 10.00% today."
    finally:
        server.close()


# ============================ Batch 3 ======================================
# Concurrency (several threads at once) and Stop.
from jarvis import brain, llm, stop  # noqa: E402

def _wait_until(check, seconds: float = 3.0) -> bool:
    """Poll `check` until it is true or the time is up (returns whether it became true)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return check()


def _bare_listener():
    """A Listener without __init__ (which loads Whisper and opens the mic), with silent fakes."""
    from jarvis.voice import listener

    lis = object.__new__(listener.Listener)
    lis.frames, lis.events = queue.Queue(), queue.Queue()
    lis._last_frame_at = time.monotonic()
    lis.vad = types.SimpleNamespace(reset_states=lambda: None, predict=lambda chunk: 0.9 if chunk.any() else 0.0)
    lis.whisper = types.SimpleNamespace(transcribe=lambda samples, **_: ([], None))  # for the GPU wake-up pass
    lis._transcribe = lambda chunks, **_: "hello"
    return lis


# --- M3: a cancelled recording must not write on the HUD afterwards -----------
@pytest.mark.parametrize("ending", ["cancel", "microphone error"])
def test_m3_no_caption_after_the_recording_was_dropped(monkeypatch, ending):
    import numpy as np

    from jarvis.voice import indicator, listener

    captions: list = []
    monkeypatch.setattr(indicator, "set_caption", captions.append)
    lis = _bare_listener()
    pass_running, let_it_finish, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_whisper(chunks, **_):
        pass_running.set()
        let_it_finish.wait(5)
        finished.set()
        return "stale words"

    lis._transcribe = slow_whisper
    speech, silence = np.ones(listener.CHUNK, np.int16), np.zeros(listener.CHUNK, np.int16)

    def next_frame(timeout):
        """Some speech, then silence: a pause is what starts a live pass."""
        time.sleep(0.005)
        if pass_running.is_set():
            if ending == "cancel":
                lis.events.put("cancel")
            else:
                raise RuntimeError("microphone stream stalled")
        next_frame.count += 1
        return speech if next_frame.count < 5 else silence

    next_frame.count = 0
    lis._next_frame = next_frame
    if ending == "cancel":
        assert lis._record_held() is None
    else:
        with pytest.raises(RuntimeError, match="stalled"):
            lis._record_held()
    captions.append("")  # converse() clears the HUD here
    let_it_finish.set()  # ...and only now does the abandoned Whisper pass finish
    assert finished.wait(2)
    time.sleep(0.1)
    assert captions[-1] == "", f"the idle HUD shows {captions[-1]!r} from a dropped recording"


# --- M4: no more requests to the model after Stop -----------------------------
@pytest.mark.parametrize("server_takes", [0.0, 0.3], ids=["stop while waiting to retry", "stop while the server is busy"])
def test_m4_stop_ends_the_retries(monkeypatch, server_takes):
    sent: list = []

    def rate_limited(method, url, **_):
        sent.append(time.monotonic())
        time.sleep(server_takes)
        return types.SimpleNamespace(status=429, data=b'{"error": {"message": "slow down"}}', headers={})

    monkeypatch.setattr(llm._pool, "request", rate_limited)
    monkeypatch.setattr(llm, "_retry_wait", lambda attempt, retry_after: 0.3)
    threading.Timer(0.1, stop.stop_everything).start()
    try:
        assert brain._open_stream("s", model="m", messages=[]) is None
        time.sleep(1.2)  # long enough for both retries of the old code
        assert len(sent) == 1, f"{len(sent) - 1} more requests were sent after Stop"
    finally:
        stop.clear()


# --- M6: Browse's queue and set of running scripts, across threads ------------
@pytest.fixture
def fake_browse(monkeypatch):
    """The real browse.py (queue, connection, Stop), talking to a stand-in for browse.exe."""
    import asyncio

    import mcp
    import mcp.client.stdio

    from jarvis.tools import browse

    box = types.SimpleNamespace(module=browse, started=[], connections=0, connect_takes=0.0)

    class Pipe:
        async def __aenter__(self):
            return None, None

        async def __aexit__(self, *_):
            return False

    class Session:
        _request_id = 1

        def __init__(self, *_):
            self.dead = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def initialize(self):
            await asyncio.sleep(box.connect_takes)
            box.connections += 1

        async def call_tool(self, _name, args):
            box.started.append(args["code"])
            if args["code"] == "die":
                # Wait for a second script to be queued behind this one, then lose the pipe.
                while browse._requests.empty():
                    await asyncio.sleep(0.01)
                self.dead = True
            if self.dead:
                raise ConnectionError("pipe closed")
            return types.SimpleNamespace(isError=False, content=[types.SimpleNamespace(text="done")])

        async def send_notification(self, _notice):
            pass

    monkeypatch.setattr(mcp, "ClientSession", Session)
    monkeypatch.setattr(mcp.client.stdio, "stdio_client", lambda *a, **k: Pipe())

    def reset():
        asyncio.run_coroutine_threadsafe(browse._reset_connection(), browse._loop).result(5)

    box.reset = reset
    reset()
    stop.clear()
    yield box
    reset()
    stop.clear()


def test_m6_running_scripts_are_tracked_on_one_thread_only(monkeypatch, fake_browse):
    touched: list = []

    class Watched(set):
        def add(self, item):
            touched.append(threading.current_thread().name)
            super().add(item)

        def discard(self, item):
            touched.append(threading.current_thread().name)
            super().discard(item)

    pending = Watched()
    monkeypatch.setattr(fake_browse.module, "_pending", pending)
    assert fake_browse.module._execute("read") == "done"
    assert _wait_until(lambda: len(touched) >= 2)
    # Stop loops over this set on the Browse thread. Another thread changing it
    # meanwhile would end that loop with "Set changed size during iteration".
    assert set(touched) == {"browse-mcp"}
    assert not pending


def test_m6_dead_pipe_reconnects_even_with_a_script_waiting(fake_browse):
    browse, errors = fake_browse.module, {}

    def run(code):
        try:
            browse._execute(code)
        except RuntimeError as e:
            errors[code] = str(e)

    first = threading.Thread(target=run, args=("die",))
    first.start()
    assert _wait_until(lambda: fake_browse.started == ["die"])
    second = threading.Thread(target=run, args=("second",))
    second.start()
    first.join(5)
    second.join(5)
    assert fake_browse.started == ["die"], "a script was sent down a dead connection"
    assert "may have run part way" in errors["die"] or "not run again" in errors["die"]
    assert "never started" in errors["second"]  # so the model knows it is safe to try again
    assert browse._execute("third") == "done"
    assert fake_browse.connections == 2


def test_m6_connection_lost_just_before_sending_is_reported_at_once(monkeypatch, fake_browse):
    browse = fake_browse.module
    connect = browse._connect

    def connects_then_drops():
        connect()
        fake_browse.reset()

    monkeypatch.setattr(browse, "_connect", connects_then_drops)
    begun = time.monotonic()
    # timeout_s is -13 because _run_once adds 15: the old code would otherwise hang for 60 s here.
    with pytest.raises(RuntimeError, match="never started"):
        browse._execute("read", timeout_s=-13)
    assert time.monotonic() - begun < 1


def test_m6_stop_while_connecting_holds_after_the_flag_is_cleared(fake_browse):
    # Connecting takes 0.8 s for real, up to ~4 s on a busy laptop. converse() clears the Stop flag ~0.5 s
    # after you press it, so the flag alone can't tell us once we're connected.
    fake_browse.connect_takes = 0.5
    threading.Timer(0.1, stop.stop_everything).start()
    threading.Timer(0.3, stop.clear).start()
    with pytest.raises(RuntimeError, match="Stopped by the user"):
        fake_browse.module._execute("click send")
    assert fake_browse.started == [], "the script ran although you had pressed Stop"


# --- M7: the watch on your mouse and keyboard ----------------------------------
def test_m7_pause_returns_only_once_the_hooks_are_gone(monkeypatch):
    from jarvis.voice import takeover

    quit_posted, unhooked = threading.Event(), []

    def unhook(handle):
        time.sleep(0.05)  # Windows needs a moment
        unhooked.append(handle)

    monkeypatch.setattr(takeover, "_user32", types.SimpleNamespace(
        GetCursorPos=lambda p: 1, PeekMessageW=lambda *a: 0, SetWindowsHookExW=lambda kind, *a: kind,
        GetMessageW=lambda *a: 0 if quit_posted.wait(5) else -1, UnhookWindowsHookEx=unhook,
        PostThreadMessageW=lambda *a: quit_posted.set(), CallNextHookEx=lambda *a: 0))
    guard = takeover.Guard()
    guard.arm()
    guard.pause()
    # Jarvis moves the mouse right after pause(): a hook still alive would take that for you.
    assert len(unhooked) == 2, "pause() returned while the old hooks were still watching"


def test_m7_drawing_in_excalidraw_counts_as_using_your_keyboard():
    from jarvis.voice import takeover

    assert "draw_in_excalidraw" in takeover.ACTING_TOOLS


def test_m7_failed_watch_keeps_the_action_in_the_conversation(monkeypatch, capsys):
    from jarvis.voice import takeover

    call = {"id": "c1", "type": "function", "function": {"name": "click", "arguments": "{}"}}
    rounds = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": "Clicked it."}]
    monkeypatch.setattr(brain, "_stream_round", lambda *a, **k: rounds.pop(0))
    monkeypatch.setattr(brain, "_system_message", lambda spoken=True: {"role": "system", "content": "x"})
    monkeypatch.setattr(brain, "_run_tool", lambda name, arguments: "Clicked Save.")
    monkeypatch.setattr(brain, "_quick_finish", lambda calls, results: None)
    monkeypatch.setattr(brain, "_set_hud", lambda **k: None)
    monkeypatch.setattr(brain.jarvis_cursor, "claim", lambda: None)
    monkeypatch.setattr(brain.jarvis_cursor, "release", lambda: None)

    def no_hook(self):
        raise OSError("couldn't watch your mouse and keyboard")

    monkeypatch.setattr(takeover.Guard, "arm", no_hook)
    try:
        assert brain.ask("click save", "m7-test", on_sentence=lambda s: None) == "Clicked it."
        kept = [m for m in brain._conversations["m7-test"] if m["role"] == "tool"]
        assert [m["content"] for m in kept] == ["Clicked Save."]
    finally:
        brain.forget("m7-test")
    assert "couldn't watch your mouse" in capsys.readouterr().out  # reported, not hidden


# --- M8: the hidden Claude Code process is always cleaned up -------------------
@pytest.fixture
def connectors(monkeypatch, tmp_path):
    """The real session code, with a small Python program in place of Claude Code."""
    from jarvis.tools import claude_connectors as mod

    real_popen, children = subprocess.Popen, []
    answers_with_an_error = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'is_error': True, 'result': 'You have hit your 5-hour limit'}), flush=True)\n"
    )

    def popen(_command, **kwargs):
        child = real_popen([sys.executable, "-c", answers_with_an_error], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(mod, "_ERR_LOG", tmp_path / "claude.log")
    monkeypatch.setattr(mod, "_SKIP_FILE", tmp_path / "claude_skip.json")
    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    session = mod._ClaudeSession()
    yield types.SimpleNamespace(mod=mod, session=session, children=children)
    if session._idle_timer:
        session._idle_timer.cancel()
    for child in children:
        child.kill()
        child.wait(5)


def test_m8_an_error_answer_closes_the_process_and_its_pipes(connectors):
    with pytest.raises(RuntimeError, match="5-hour limit"):
        connectors.session.ask("any mail?")
    child = connectors.children[0]
    assert connectors.session._process is None, "~600 MB stays in use for 10 minutes after an error"
    assert child.returncode is not None, "killed but never waited for"
    assert child.stdin.closed
    assert _wait_until(lambda: child.stdout.closed)


def test_m8_failed_start_closes_the_log(connectors, monkeypatch):
    opened: list = []

    def no_start(_command, **kwargs):
        opened.append(kwargs["stderr"])
        raise FileNotFoundError("claude is gone")

    monkeypatch.setattr(connectors.mod.subprocess, "Popen", no_start)
    with pytest.raises(FileNotFoundError):
        connectors.session.ask("any mail?")
    assert opened[0].closed and connectors.session._errlog is None


@pytest.mark.parametrize("content", ["{broken", '{"a": 1}', "[1, 2]"])
def test_m8_damaged_skip_list_is_reported_and_learned_again(connectors, capsys, content):
    mod = connectors.mod
    mod._SKIP_FILE.write_text(content, encoding="utf-8")
    assert mod._skipped_servers() == []
    assert "claude_skip.json" in capsys.readouterr().out
    assert mod._learn_skips(["claude.ai Gmail", "vibe-trading"])  # the next session rebuilds the file
    assert mod._skipped_servers() == ["vibe-trading"]


# --- M12: a typed request is never swallowed by a recording --------------------
def test_m12_typed_request_ends_the_follow_up_and_is_answered_next():
    lis = _bare_listener()
    lis.events.put(("typed", "what's the time"))
    begun = time.monotonic()
    assert lis.record_utterance(3.0, watch_key=True) is None
    assert time.monotonic() - begun < 1, "it waited for speech although you had typed"
    assert lis.events.get_nowait() == ("typed", "what's the time")  # the main loop answers it now


@pytest.mark.parametrize("ending, heard", [("send", "hello"), ("cancel", None)])
def test_m12_typed_request_survives_push_to_talk(ending, heard):
    import numpy as np

    from jarvis.voice import listener

    lis = _bare_listener()
    lis.frames.put(np.zeros(listener.CHUNK, np.int16))
    lis.events.put(("typed", "what's the time"))
    lis.events.put(ending)
    assert lis._record_held() == heard
    assert lis.events.get_nowait() == ("typed", "what's the time")
