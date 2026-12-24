"""
The settings window:  python -m jarvis.settings

A native window (pywebview, which shows an HTML page through Microsoft
Edge WebView2) that edits .env. It runs as its OWN process, not inside
Jarvis, for two reasons:
  - pywebview must own its process's main thread, and Jarvis's main thread
    is busy listening.
  - It must open even when Jarvis can't start (say, a missing API key), so
    it never imports jarvis.config, which would stop at that missing key.

How the page talks to Python: pywebview exposes the public methods of the
Api class below to the page's JavaScript as window.pywebview.api.<name>(),
and each call returns a Promise with the method's return value.

Only one window at a time: a second launch brings the open one to the front.
"""

import csv
import ctypes
import os
import secrets
import subprocess
import sys
import winsound
from pathlib import Path

import psutil
import sounddevice as sd
import webview

from jarvis import running
from jarvis.settings import store
from jarvis.stop import KEEP_OPEN
from jarvis.settings.schema import SECTION_GROUPS, SECTIONS, SETTINGS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TITLE = "Jarvis Settings"
ICON = ROOT / "jarvis" / "assets" / "jarvis.ico"  # made by python -m jarvis.assets.make_icon
APP_ID = "Jarvis.Settings"  # Windows "app ID": its own taskbar group, not python.exe's
TASK = "Jarvis"  # the Windows login task that runs main.py
_NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW: helper commands flash no console


def _microphones() -> list[str]:
    """Names of every microphone Windows lists (each once)."""
    names: list[str] = []
    for device in sd.query_devices():
        if device["max_input_channels"] > 0 and device["name"] not in names:
            names.append(device["name"])
    return names


def _task_state() -> str | None:
    """The login task's state ("Ready", "Running", "Disabled"), or None if it doesn't exist."""
    result = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK, "/FO", "CSV", "/NH"],
        capture_output=True, text=True, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0:
        return None
    # One CSV line: "\Jarvis","<next run time>","<status>"
    return next(csv.reader([result.stdout.strip()]))[-1]


def _jarvis_processes() -> list[psutil.Process]:
    """Running copies of Jarvis (python or pythonw running this folder's main.py)."""
    found = []
    for proc in psutil.process_iter(["name"]):
        try:
            if not (proc.info["name"] or "").lower().startswith("python"):
                continue  # only look closer at Python processes (reading every cwd is slow)
            if "main.py" in " ".join(proc.cmdline()) and Path(proc.cwd()) == ROOT:
                found.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


class Api:
    """Everything the page can ask Python to do."""

    def state(self) -> dict:
        values = store.read()
        sections = []
        for name in SECTIONS:
            rows = []
            for s in SETTINGS:
                if s.section != name:
                    continue
                row = {
                    "env": s.env, "label": s.label, "kind": s.kind, "hint": s.hint,
                    "default": s.default, "choices": s.choices, "required": s.required,
                    "min": s.minimum, "max": s.maximum, "set": s.env in values,
                    "needs": s.needs, "advanced": s.advanced,
                }
                # Secrets never go to the page unless you press Reveal.
                row["value"] = None if s.kind == "secret" else values.get(s.env)
                if s.kind == "mic":
                    row["choices"] = _microphones()
                rows.append(row)
            sections.append({"name": name, "group": SECTION_GROUPS[name], "settings": rows})
        voices = {p.stem.removeprefix("kokoro_") for p in (DATA / "voice_samples").glob("kokoro_*.wav")}
        return {
            "sections": sections,
            "task": _task_state(),
            "status": running.status(),
            "voice_samples": sorted(voices),
        }

    def status(self) -> str:
        """ "off", "starting" or "ready": the page asks this every second or so."""
        return running.status()

    def save(self, changes: dict) -> dict:
        return store.save(changes)

    def new_token(self) -> str:
        """A strong random password for the MCP server (43 characters)."""
        return secrets.token_urlsafe(32)

    def reveal(self, env: str) -> str:
        return store.read().get(env, "")

    def play_voice(self, voice: str) -> None:
        sample = DATA / "voice_samples" / f"kokoro_{voice}.wav"
        if not sample.exists():
            raise FileNotFoundError(f"No sample for {voice}")
        winsound.PlaySound(str(sample), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def restart(self) -> None:
        """Quit the running Jarvis (if it runs) and start it through the login task."""
        if _task_state() is None:
            raise RuntimeError(f"No '{TASK}' login task found. Start Jarvis by hand with: python main.py")
        me = os.getpid()
        old = _jarvis_processes()
        for proc in old:
            # Same rules as the tray's Quit (stop.quit_jarvis): kill helpers
            # like Claude Code and Browse with their children, but spare
            # GridCraft and browser windows, and this settings window (Jarvis
            # may have started it, which makes it Jarvis's child).
            for child in proc.children():
                try:
                    if child.pid == me or child.name().lower() in KEEP_OPEN:
                        continue
                    for process in child.children(recursive=True) + [child]:
                        process.kill()
                except psutil.Error:  # already gone
                    pass
            proc.kill()
        # Wait for the ones we killed. Searching again could miss one that is
        # still closing, and the new Jarvis would see it and refuse to start.
        psutil.wait_procs(old, timeout=5)
        subprocess.run(["schtasks", "/Run", "/TN", TASK], check=True, capture_output=True, creationflags=_NO_WINDOW)

    def set_run_at_login(self, on: bool) -> str | None:
        flag = "/ENABLE" if on else "/DISABLE"
        subprocess.run(["schtasks", "/Change", "/TN", TASK, flag], check=True, capture_output=True, creationflags=_NO_WINDOW)
        return _task_state()

    def reset_pill(self) -> None:
        """Forget where the overlay's dial was dragged to (data/orb.json)."""
        (DATA / "orb.json").unlink(missing_ok=True)

    def open_log(self) -> None:
        os.startfile(DATA / "jarvis.log")

    def open_data(self) -> None:
        os.startfile(DATA)


def _brand_taskbar_button(window) -> None:
    """Make the taskbar treat this window as "Jarvis Settings", not Python.

    The window's own icon only covers the title bar and Alt+Tab. The taskbar
    button, its hover name, a pinned button and the right-click (jump list)
    entry come from the window's "property store": a small key/value list
    Windows keeps per window. Without these keys the taskbar falls back to
    the program that owns the window, pythonw.exe, so it shows the Python
    logo and the name "Python". Windows only accepts the icon and name
    together with a "relaunch command", the command a pinned button runs.
    """
    from win32com.propsys import propsys, pscon  # pywin32: Windows COM from Python

    hwnd = window.native.Handle.ToInt64()  # the WinForms window's Windows handle
    props = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
    # A pinned button starts in whatever folder Windows picks (often
    # C:\\Windows, where pywebview's .NET bridge fails to load), so the
    # command first moves into the project folder; "python -c" imports from
    # the current folder, so that also lets it find the jarvis package.
    # Windows caps this string at 260 characters, hence no spaces.
    relaunch = (f'"{sys.executable}" -c "import os,runpy;os.chdir(r\'{ROOT}\');'
                f'runpy.run_module(\'jarvis.settings\',run_name=\'__main__\')"')
    for key, value in (
        (pscon.PKEY_AppUserModel_ID, APP_ID),
        (pscon.PKEY_AppUserModel_RelaunchCommand, relaunch),
        (pscon.PKEY_AppUserModel_RelaunchDisplayNameResource, TITLE),
        (pscon.PKEY_AppUserModel_RelaunchIconResource, f"{ICON},0"),  # first icon in the .ico
    ):
        props.SetValue(key, propsys.PROPVARIANTType(value))
    props.Commit()


def _dark_apps() -> bool:
    """Is Windows set to dark apps? (The page itself follows this through CSS.)"""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
    except FileNotFoundError:
        return False  # never changed: Windows' default is light


def _focus_existing() -> None:
    hwnd = ctypes.windll.user32.FindWindowW(None, TITLE)
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, 9)  # 9 = SW_RESTORE
        ctypes.windll.user32.SetForegroundWindow(hwnd)


def main() -> None:
    # One window at a time (a named mutex lives until this process exits).
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\JarvisSettings")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        _focus_existing()
        sys.exit(0)
    page = (Path(__file__).parent / "window.html").read_text(encoding="utf-8")
    # Windows groups taskbar buttons by an "app ID"; without our own, this
    # window would join python.exe's group and show Python's icon there.
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    window = webview.create_window(TITLE, html=page, js_api=Api(), width=960, height=700,
                                   min_size=(780, 540),
                                   # What shows for the moment before the page is drawn: the
                                   # page's own background, so nothing flashes.
                                   background_color="#0B1318" if _dark_apps() else "#F4F7F8")
    # before_show runs once the native window exists but before Windows
    # makes its taskbar button, which is when the taskbar reads these.
    window.events.before_show += _brand_taskbar_button
    webview.start(icon=str(ICON))  # the Jarvis mark in the title bar
    del mutex


if __name__ == "__main__":
    main()
