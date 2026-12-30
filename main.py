"""
main.py: starts everything. This is what runs at login.

  python main.py            voice (hotkey, notch, optional wake word) + reminders clock
  python main.py --server   also the web API (server.py) on 127.0.0.1:8000
  python main.py --no-voice reminders (+ server) only, no microphone

When started at login there is no terminal window, so everything Jarvis
prints also goes to data/jarvis.log. Open that file to see what it heard,
which tools it used, how long each step took, and any errors.

Only ONE copy may run (two would both answer "Jarvis" and fight over the
mic); a second copy writes a line to the log and exits.
"""

import argparse
import ctypes
import os
import sys
import threading
import time
from pathlib import Path

import psutil

from jarvis import blas, running  # light: they read no settings, so they can't fail on a bad .env

# The log path is built from this file's own folder, NOT from jarvis.config:
# importing config can fail (a missing .env key), and under pythonw (the login
# task) there is no window, so that failure must land in the log to be seen.
# config.DATA_DIR is the same folder (project root / "data").
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_PATH = DATA_DIR / "jarvis.log"
# When the log passes this size it is renamed to jarvis.log.1 (replacing the
# older one) and a fresh log starts, so it never grows without limit.
LOG_MAX_BYTES = 5 * 1024 * 1024

# --- single instance --------------------------------------------------------
# A "named mutex" is a Windows lock that any program can look up by name.
# The first copy of Jarvis creates it; Windows then tells a second copy
# "already exists" (error 183), and that copy quits. Windows removes the
# lock by itself when the first copy exits, even if it crashes.
_ERROR_ALREADY_EXISTS = 183
_mutex = ctypes.windll.kernel32.CreateMutexW(None, False, running.MUTEX)
if ctypes.windll.kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
    message = "[jarvis] another copy is already running; this one exits.\n"
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(message)
    if sys.stdout:  # None under pythonw (no window)
        sys.stdout.write(message)
    sys.exit(1)

# --- priority while starting --------------------------------------------------
# Right after login dozens of programs start at once and share the processor, so
# Jarvis took 60-98 s to get ready. One step above normal, Windows serves it
# before them. Measured 2026-12-19 with every core busy: ready in 2.0-2.4 s
# instead of 8.4-9.9 s. Only for the start: _back_to_normal_priority() below
# ends it once Whisper is loaded, so Jarvis never slows your other apps later.
psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)

# numpy first, with one maths thread: about 610 MB less committed memory (jarvis/blas.py).
# It must come before the imports further down, which load numpy.
blas.load_numpy()


def _back_to_normal_priority() -> None:
    psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
    print("[jarvis] start finished: back to normal priority")


# --- log file ---------------------------------------------------------------
class _RotatingLog:
    """
    data/jarvis.log that rotates itself WHILE Jarvis runs, not only at start.

    Jarvis can run for weeks without a restart, so checking the size only at
    startup let the log grow without limit. After each write we compare the
    file's size (f.tell(), which costs nothing) with LOG_MAX_BYTES; past it,
    the file becomes jarvis.log.1 (replacing the older one) and a new
    jarvis.log starts. Both stdout and stderr write through this one object,
    and its lock keeps a rotation from cutting a line in half.
    """

    def __init__(self, path: Path, max_bytes: int):
        self.path, self.max_bytes = path, max_bytes
        self._lock = threading.Lock()
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self._limit = max_bytes  # rotate when the file passes this size
        self._rotate_if_full()

    def _rotate_if_full(self) -> None:
        if self.f.tell() <= self._limit:
            return
        self.f.close()
        try:
            os.replace(self.path, self.path.with_name("jarvis.log.1"))
            self._limit = self.max_bytes
        except OSError:
            # Another program holds the old log open (Windows refuses the
            # rename). Keep writing to the same file and try again after
            # another 1 MB, rather than on every single line.
            self._limit += 1024 * 1024
        self.f = open(self.path, "a", encoding="utf-8", buffering=1)

    def write(self, text: str) -> None:
        with self._lock:
            self.f.write(text)
            self._rotate_if_full()

    def flush(self) -> None:
        with self._lock:
            self.f.flush()


class _Tee:
    """Write everything to both the console (if any) and the timestamped log file."""

    # Some libraries inspect sys.stdout.encoding or isatty() before printing.
    encoding = "utf-8"

    def __init__(self, stream, log):
        self.stream, self.log = stream, log
        self._lock = threading.Lock()
        self._at_line_start = True  # tracks whether the next char starts a new log line

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        if not text:
            return 0
        with self._lock:
            if self.stream:
                self.stream.write(text)
            # Prefix every new line in data/jarvis.log with [HH:MM:SS] so timing
            # gaps and background errors can be matched to the exact wall-clock time.
            stamp = time.strftime("[%H:%M:%S] ")
            out_parts = []
            for part in text.splitlines(keepends=True):
                if self._at_line_start:
                    out_parts.append(stamp)
                out_parts.append(part)
                self._at_line_start = part.endswith(("\n", "\r"))
            self.log.write("".join(out_parts))
            self.log.flush()
        return len(text)

    def flush(self) -> None:
        with self._lock:
            if self.stream:
                self.stream.flush()
            self.log.flush()


log = _RotatingLog(LOG_PATH, LOG_MAX_BYTES)
# Under pythonw.exe (no window) sys.stdout is None; _Tee handles that.
_HAS_CONSOLE = sys.stdout is not None  # False under pythonw.exe
sys.stdout = _Tee(sys.stdout, log)
sys.stderr = _Tee(sys.stderr, log)
# The first line of every start (2026-12-30). After a reboot, 40 of the 70-80 s
# to "ready" pass before anything else is logged, and nothing said where. This
# splits it: Windows booting and the task's own delay, then Python loading.
print(f"[timing] log open {time.time() - psutil.Process().create_time():.1f}s after the process started, "
      f"{time.time() - psutil.boot_time():.0f}s after Windows started")

# Only now, with the log in place, read the settings.
try:
    from jarvis import config  # noqa: E402
except SystemExit as error:
    # config raises SystemExit("Missing required setting ...") for a bad .env.
    # Write it to the log, and with no console also show it in a message box,
    # so Jarvis never just vanishes at login without saying why.
    print(f"[jarvis] cannot start: {error}")
    if not _HAS_CONSOLE:
        _MB_ICONERROR = 0x10
        ctypes.windll.user32.MessageBoxW(None, f"Jarvis cannot start.\n\n{error}", "Jarvis", _MB_ICONERROR)
    raise

parser = argparse.ArgumentParser(description="Jarvis")
parser.add_argument("--server", action="store_true", help="also run the web API (server.py)")
parser.add_argument("--no-voice", action="store_true", help="don't use the microphone")
args = parser.parse_args()

if not args.no_voice:
    # The speech model loads in a background thread WHILE the brain and tools
    # import below (mostly C++ and disk work, so the two overlap instead of
    # adding up). The Listener picks it up when it is ready (jarvis/voice/whisper.py).
    from jarvis.voice import whisper  # noqa: E402

    whisper.start_loading()

    if config.INDICATOR or config.PILL:
        # The display opens first, so you see at once that Jarvis is starting:
        # a short line fills in the notch (set_boot below) until it is
        # ready. Before, nothing showed for the whole start.
        from jarvis.voice import hotkey, indicator  # noqa: E402

        indicator.set_boot(0.2)
        indicator.start(show_hud=config.INDICATOR, show_pill=config.PILL,
                        keys=(hotkey.key_label(config.HOTKEY), hotkey.key_label(config.TYPE_HOTKEY)))

from jarvis import brain, tray  # noqa: E402  (brain loads tools; prints which are on)
from jarvis.tools import reminders  # noqa: E402

_t_imports = time.monotonic()  # for the startup timing line below

tray.start()  # tray icon: click = Talk (or Stop when busy), right-click = menu

reminders.start_scheduler()
# A network call in a background thread: it barely uses the CPU, so it can
# overlap the model loading below without slowing it.
brain.warm_up()  # one tiny request now, so your first command isn't the slow one


def _start_helpers() -> None:
    """
    Connect to the owner's browser. Called only once Jarvis is READY, so it
    doesn't compete with the start; the line is open long before anyone asks
    for a web search.

    The hidden Claude Code (Gmail, Calendar, Drive) is NOT started here any
    more: it holds ~600 MB while it waits, and account questions are rare.
    It starts on the first one instead (jarvis/tools/claude_connectors.py).
    """
    if config.ALLOW_DESKTOP:
        from jarvis.tools import browse, desktop

        browse.warm_up()  # the browser asks the owner to click Allow: now, not on the first search
        # The Start-menu app list for open_app: a PowerShell run of ~2.6 s
        # that used to start at import time, during the start (AUDIT M2).
        if args.no_voice:
            desktop.start_loading_apps()
        else:
            from jarvis.voice import app_icons

            desktop.start_loading_apps(then=app_icons.load)  # the icons are for the command bar
    if config.CURSOR_TINT and not args.no_voice:
        from jarvis.voice import jarvis_cursor

        # An earlier crash may have left the pointer blue. Reloading the
        # pointer scheme costs ~1.7 s, so it waits until Jarvis is ready (AUDIT M2).
        jarvis_cursor.reset_after_crash()

    def preload() -> None:
        # Libraries kept out of the start (see PRELOAD in laptop.py and web.py),
        # imported now so the first volume, brightness or web-page command
        # doesn't wait for them either.
        import importlib

        from jarvis.tools import laptop, web

        for name in (*laptop.PRELOAD, *web.PRELOAD, "jarvis.answers"):
            importlib.import_module(name)

    threading.Thread(target=preload, daemon=True, name="preload").start()
    if config.MCP:
        from jarvis import mcp_server

        # Other programs (Claude Code...) can read the screen and ask for
        # clicks; every click waits for your spoken yes. Its own thread, which
        # also does the slow imports, so it adds nothing to the start.
        mcp_server.start()

if args.server:
    import uvicorn  # noqa: E402

    import server  # noqa: E402

    threading.Thread(
        target=uvicorn.run, args=(server.app,), kwargs={"host": "127.0.0.1", "port": 8000},
        daemon=True, name="server",
    ).start()

if args.no_voice:
    running.mark_ready()
    _start_helpers()
    _back_to_normal_priority()
    threading.Event().wait()  # keep the program alive for reminders/server
else:
    from jarvis import approval  # noqa: E402
    from jarvis.voice import indicator  # noqa: E402

    indicator.set_boot(0.6)
    from jarvis.voice import listener as listener_mod  # noqa: E402
    from jarvis.voice.listener import Listener  # noqa: E402

    _t_voice_imports = time.monotonic()

    # Let the tray menu pause/resume microphone listening without importing
    # listener.py from tray.py (avoids circular imports and GPU init in --no-voice).
    tray.set_pause_toggle(listener_mod.is_paused, listener_mod.set_paused)
    from jarvis import remote, suggest  # noqa: E402

    def _known_apps() -> dict:
        if not config.ALLOW_DESKTOP:
            return {}
        from jarvis.tools import desktop

        return desktop.app_names()

    def _open_apps() -> list:
        if not config.ALLOW_DESKTOP:
            return []
        from jarvis.tools import windows

        return windows.open_apps()

    # What the command bar offers while you type.
    suggest.use(brain.TOOL_FUNCTIONS, _known_apps, _open_apps)
    # The display shows Yes and No buttons while a question waits for you, two
    # grey bars while listening is paused, and the time left of a running timer.
    indicator.set_sources(question=approval.waiting, paused=listener_mod.is_paused,
                          resume=lambda: listener_mod.set_paused(False), live=reminders.live, suggest=suggest.find,
                          tagged=suggest.tagged)
    indicator.set_boot(0.85)
    listener = Listener()
    # The notch (or its mic) and a left-click on the tray icon: talk, or stop if busy.
    indicator.set_talk_handler(listener.request_talk)
    indicator.set_type_handler(listener.request_typed)  # Enter in the typing box, and the display's buttons
    tray.set_talk_action(listener.request_talk)

    def _from_outside(text: str) -> str:
        """A request from another program on this laptop: the Jarvis window, or `python -m jarvis.remote "..."`."""
        import re

        if cancelled := re.fullmatch(r"cancel reminder (\d+)", text):
            # The Cancel button in the window. Done here at once, also while Jarvis is busy.
            print(f"[remote] {reminders.cancel_reminder(int(cancelled.group(1)))}")
            return ""
        return listener.request_from_outside(text)

    try:
        remote.serve(_from_outside)
    except OSError as e:  # e.g. another copy still holds the line: everything else works without it
        print(f"[remote] other programs can't reach Jarvis: {e}")
    if config.MCP:
        from jarvis import mcp_server  # noqa: E402 (light: the server's libraries load later)

        # How a program's request is put to you: out loud, then the mic opens.
        approval.set_announcer(mcp_server.announcer(listener))
    indicator.set_boot(None)  # ready: all arcs lit
    running.mark_ready()  # and the settings window can say so
    # One line per start in data/jarvis.log, so a slow start shows WHERE the
    # time went. "python" is from the moment Windows created the process
    # (psutil reads that), which covers starting the interpreter itself.
    _now = time.monotonic()
    _since_launch = time.time() - psutil.Process().create_time()
    _launch = _now - _since_launch  # the process start, on the monotonic clock
    print(
        f"[timing] startup {_since_launch:.1f}s to ready: python + imports {_t_imports - _launch:.1f}s, "
        f"voice imports {_t_voice_imports - _t_imports:.1f}s, models and mic {_now - _t_voice_imports:.1f}s"
    )
    _start_helpers()  # only now, so they don't slow the start (see _start_helpers)

    def _when_whisper_is_in() -> None:
        try:
            whisper.get()  # waits for the load; a failed load raises (and is reported when you speak)
        finally:
            _back_to_normal_priority()

    threading.Thread(target=_when_whisper_is_in, daemon=True, name="start-priority").start()
    listener.run()  # prints "[voice] ready"
