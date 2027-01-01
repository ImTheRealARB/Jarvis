"""
desktop.py: lets Jarvis see and operate your Windows apps.

Fast native Win32 paths (tens of milliseconds):
  - open_app(name): Start-menu lookup + os.startfile + foreground focus
  - type_text(text): atomic SendInput with UTF-16LE Unicode + Enter/Tab keys
  - press_keys(keys): atomic SendInput shortcuts (ctrl+s, alt+tab, enter...)
  - open_website(url, keep_scrolling, seconds): Brave + foreground + autoscroll
  - play_youtube(query): first YouTube result opened playing, no screenshot

  - new_calendar_event(...): Google Calendar with the event filled in; you press Save

Reading an app's controls:
  - desktop(args): agent-desktop CLI, reading commands only, with stop-pollable Popen tree kill.
"""

import ctypes
import json
import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
import winreg
from datetime import date, datetime, timedelta
from urllib.parse import urlencode, urlparse

import psutil

from jarvis import admin, approval, config, instant, stop
from jarvis.instant import DRY_RUN_PREFIX  # dry-run results start with it (JARVIS_DRY_RUN)
from jarvis.tools import clicking, standing, uia
from jarvis.tools.schema import tool
from jarvis.tools.screen import front_window_title


def _find(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"JARVIS_ALLOW_DESKTOP is on but {name} is not installed (npm i -g {name}).")
    return path


_DESKTOP_EXE = _find("agent-desktop")
# Program name -> the word its window titles carry. Used only when Windows won't
# say which browser is the default.
_BROWSERS = {"brave.exe": "Brave", "chrome.exe": "Chrome", "msedge.exe": "Edge", "firefox.exe": "Firefox",
             "opera.exe": "Opera", "vivaldi.exe": "Vivaldi"}
_STOPPED_WAITING = "Stopped by the user while waiting for the window."
_MAX_OUTPUT_CHARS = 6000

# --- 64-bit Win32 signatures -------------------------------------------------
# Our own handles, not the shared ctypes.windll ones (CLAUDE.md "ctypes rule"):
# a signature set on ctypes.windll.user32 changes that function for every
# library in the program, so ours could break pystray's or pywebview's calls.
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.GetCurrentThreadId.restype = ctypes.c_uint32

_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = ctypes.c_void_p
_user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
_user32.GetWindowThreadProcessId.restype = ctypes.c_uint32
_user32.AttachThreadInput.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool]
_user32.AttachThreadInput.restype = ctypes.c_bool
_user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
_user32.SetForegroundWindow.restype = ctypes.c_bool
_user32.BringWindowToTop.argtypes = [ctypes.c_void_p]
_user32.BringWindowToTop.restype = ctypes.c_bool
_user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
_user32.ShowWindow.restype = ctypes.c_bool
_user32.IsIconic.argtypes = [ctypes.c_void_p]
_user32.IsIconic.restype = ctypes.c_bool
_user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
_user32.IsWindowVisible.restype = ctypes.c_bool
_user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.EnumWindows.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_user32.EnumWindows.restype = ctypes.c_bool
_user32.keybd_event.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_size_t]
_user32.keybd_event.restype = None


def _kill_tree(pid: int) -> None:
    # Kill the helper and everything it started. A child can exit between the
    # listing and the kill (NoSuchProcess), and Windows can refuse a process
    # that is already shutting down (AccessDenied); neither should crash the
    # tool that asked for the kill, so each process is handled on its own.
    try:
        parent = psutil.Process(pid)
        family = parent.children(recursive=True) + [parent]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return
    for process in family:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def _run(exe: str, args: list[str], timeout_s: float = 90.0) -> str:
    """
    Run agent-desktop via Popen and poll stop.requested() every 0.1 s so pressing
    Stop kills the subprocess tree immediately instead of blocking for 90 s.
    """
    process = subprocess.Popen(
        [exe, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.monotonic() + timeout_s
    while True:
        # communicate() READS the pipes while it waits. The old loop only
        # polled for exit and read afterwards: a Windows pipe holds about
        # 4 KB, so a bigger snapshot made agent-desktop block on a full pipe
        # while we blocked waiting for it to exit, a deadlock that always
        # ended in the 90 s timeout. A short timeout keeps the Stop check
        # responsive; communicate() can be called again after TimeoutExpired
        # and keeps what it has read so far.
        try:
            stdout, stderr = process.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            pass
        if stop.requested():
            _kill_tree(process.pid)
            process.communicate()  # reap the killed process and close its pipes
            return "Stopped by the user."
        if time.monotonic() > deadline:
            _kill_tree(process.pid)
            process.communicate()
            raise RuntimeError(f"agent-desktop timed out after {timeout_s:.0f} s.")
    output = (stdout or "") + (stderr or "")
    return output[:_MAX_OUTPUT_CHARS]


# agent-desktop can also click, type and close apps. Those commands went round
# the yes that click() asks for (AUDIT-2026-12-17 H1), and click, type_text and
# press_keys are faster anyway, so only the reading ones are let through. A list
# of what IS allowed, so a command added in a later version stays blocked.
_READING = frozenset({"snapshot", "find", "get", "is", "list-windows", "list-displays", "list-apps", "list-surfaces"})


def desktop(args: list[str]) -> str:
    """Run one reading command of agent-desktop, e.g. ['snapshot', '--app', 'Spotify', '-i', '--compact']."""
    if not args or args[0] not in _READING:
        return (f"Not run: desktop only reads ({', '.join(sorted(_READING))}, and that word must come first). "
                "To act, use click, type_text, press_keys or open_app.")
    return _run(_DESKTOP_EXE, args)


# --- Websites & autoscroll --------------------------------------------------
_SITE_ALIASES = {"x": "x", "youtu": "youtube", "t": "x"}
_STRIP_SUBDOMAINS = ("www.", "m.", "open.", "app.", "web.", "mail.", "docs.", "music.", "play.", "mobile.")


def _site_hint(url: str) -> str:
    """Extract a clean site keyword from a URL for window matching (e.g. 'instagram', 'youtube')."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    for prefix in _STRIP_SUBDOMAINS:
        if host.startswith(prefix):
            host = host[len(prefix):]
    token = host.split(".")[0] if host else ""
    return _SITE_ALIASES.get(token, token)


def _default_browser() -> str | None:
    """
    The program Windows opens https links with ("chrome.exe"), or None when the
    registry doesn't say (some Store browsers register no command line).
    """
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\Shell\Associations"
                                                      r"\UrlAssociations\https\UserChoice") as key:
            prog_id = winreg.QueryValueEx(key, "ProgId")[0]
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, prog_id + r"\shell\open\command") as key:
            command = winreg.QueryValueEx(key, "")[0]
    except OSError as e:
        print(f"[jarvis] can't read the default browser from the registry ({e}): looking for any known browser")
        return None
    # '"C:\...\chrome.exe" --single-argument %1' (the path is sometimes unquoted)
    found = re.match(r'\s*"([^"]+\.exe)"|\s*(.+?\.exe)', command, re.I)
    if not found:
        print(f"[jarvis] no program in the default browser's command {command!r}: looking for any known browser")
        return None
    return os.path.basename(found.group(1) or found.group(2)).lower()


def _titles(programs: set[str]) -> dict[int, str]:
    """The title of every visible window of these programs, by handle."""
    found: dict[int, str] = {}

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def look(hwnd, _):
        length = _user32.GetWindowTextLengthW(hwnd)
        if length and _user32.IsWindowVisible(hwnd) and _program_name(hwnd) in programs:
            buffer = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buffer, length + 1)
            found[int(hwnd)] = buffer.value
        return True

    _user32.EnumWindows(look, 0)
    return found


def open_website(url: str, keep_scrolling: bool = False, seconds: float | None = None, speed: str | None = None) -> str:
    """
    Open a web page in your default browser, bring it to the front,
    and optionally start autoscroll in the same call (see autoscroll for
    `seconds` and `speed`).
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if keep_scrolling and _one_at_a_time(url):
        # One video at a time: move on when it ENDS, which only the page knows
        # (standing.py). Only if the browser can't be reached is it a key press every few seconds.
        try:
            return f"Opened {url} in front. Scrolling. " + standing.start(url, *_video_rule(seconds), sure=True)
        except RuntimeError as e:
            if stop.requested():
                return _STOPPED_WAITING
            print(f"[jarvis] can't follow the videos ({e}): a fixed pace instead")
    site = _site_hint(url)
    default = _default_browser()
    programs = {default} if default else set(_BROWSERS)
    titles = _titles(programs)  # as they are BEFORE, so the new tab shows as a change
    webbrowser.open(url)

    # First try matching a browser window whose title includes the site name (4 s).
    # If the page title omits the domain (e.g. GitHub repos, Google Docs, or
    # web apps), fall back to the topmost visible browser window (up to 2 s more).
    deadline = time.monotonic() + 4.0
    hwnd = None
    turned_at = None  # when the browser came to the front with a new tab in it
    while time.monotonic() < deadline and not stop.requested():
        hwnd = _find_window(site, program=programs) if site else None
        if hwnd:
            break
        # The new tab is there, only its title hasn't loaded. On a slow
        # connection that took all 4 s of this wait (2026-12-30). Scrolling needs
        # no more than the tab. Otherwise the page gets another second, because
        # the model may want to read it next.
        front = _user32.GetForegroundWindow()
        if front and _program_name(front) in programs and _titles(programs).get(front) != titles.get(front):
            turned_at = turned_at or time.monotonic()
            if keep_scrolling or time.monotonic() - turned_at > 1.0:
                hwnd = front
                break
        time.sleep(0.05)  # poll often: the page counts as soon as its window shows

    if hwnd is None:
        fallback_deadline = time.monotonic() + 2.0
        while time.monotonic() < fallback_deadline and not stop.requested():
            hwnd = _find_window("", program=programs)
            if hwnd:
                break
            time.sleep(0.05)

    # After Stop this function is still running in its own thread, but nobody
    # waits for it: it must not pull a window in front of what you do next.
    if stop.requested():
        return _STOPPED_WAITING
    if hwnd is None:
        # The page did open, so this is not an error. It deliberately does not
        # start with "Opened ", so the model takes over and tells you.
        return (f"Sent {url} to the browser, but its window didn't show up within 6 s, so it was not brought to the "
                "front" + (" and not scrolled." if keep_scrolling else "."))

    _bring_to_front(hwnd)
    if not keep_scrolling:
        return f"Opened {url}; its browser window ('{front_window_title()}') is in front."

    # Autoscroll runs while this word is in the front window's title: the site's
    # name if it is there, else the browser's.
    title = front_window_title()
    program = _program_name(hwnd)
    browser_word = _BROWSERS.get(program, program.removesuffix(".exe"))
    # No site name in the title yet: scroll_loop waits for it, and settles for the
    # browser's name if it never comes.
    known = not site or re.search(rf"\b{re.escape(site)}\b", title, re.I)
    scroll_token, other = (site or browser_word), (None if known else browser_word)
    # Reels and Shorts move one video per press; every other page (a feed,
    # an article) is read, so it scrolls steadily. Decided here from the
    # address, not left to the model: on 2026-12-19 "open Twitter and scroll"
    # got the Reels pace (one press every 10 s, ~40 px) and looked dead.
    # The other way round too: on 2026-12-30 the model sent speed "normal" for
    # Reels, and 3 videos a second flew by. The page decides, not the model.
    speed = None if _one_at_a_time(url) else speed or "normal"
    return f"Opened {url} in front. " + autoscroll(window=scroll_token, seconds=seconds, speed=speed, other=other)


# --- A calendar event, filled in for you ---------------------------------------
def new_calendar_event(title: str, start: str, end: str | None = None, location: str | None = None,
                       details: str | None = None) -> str:
    """
    Open Google Calendar's "new event" page with everything filled in.

    You press Save. Jarvis used to create events through the Claude helper,
    which also reads your email: a malicious mail could have made it invite
    strangers in your name (AUDIT-2026-12-17 H1). This also takes a second
    or two instead of 25-45 s.
    """
    if "T" in start:  # a time: "2026-12-20T15:00"
        begins = datetime.fromisoformat(start)
        ends = datetime.fromisoformat(end) if end else begins + timedelta(hours=1)
        dates = f"{begins:%Y%m%dT%H%M%S}/{ends:%Y%m%dT%H%M%S}"
    else:  # whole days: Google wants the day AFTER the last one as the end
        first = date.fromisoformat(start)
        last = date.fromisoformat(end) if end else first
        dates = f"{first:%Y%m%d}/{last + timedelta(days=1):%Y%m%d}"
    fields = {"action": "TEMPLATE", "text": title, "dates": dates, "ctz": config.TIMEZONE,
              "location": location, "details": details}
    open_website("https://calendar.google.com/calendar/render?" + urlencode({k: v for k, v in fields.items() if v}))
    return "The event is filled in. Press Save to add it."


# --- Play on YouTube in one step ----------------------------------------------
# "Play X on YouTube" used to take three model rounds plus a screenshot click
# (open the search page, look at the screen, click the first result: ~8 s).
# Here Jarvis reads YouTube's search page itself (~0.8 s, no screenshot),
# takes the first real video and opens its watch page, which starts playing.
# The page embeds its results as JSON; each normal result is a
# "videoRenderer" with an 11-character videoId and its title. Ads and Shorts
# use other renderer names, so this pattern skips them.
# Between the videoId and its title sit the thumbnail URLs. That gap was
# 380-450 characters on 2026-12-16 and varies by search ("carnatic violin"
# ~430), so the old limit of 400 found no video for some searches. 1500
# leaves room for longer thumbnail lists; the lazy .*? still stops at the
# FIRST title after the videoId, which is that video's own.
# The title group is ((?:\\.|[^"\\])*): "an escaped character (\" or \\),
# or anything that is not a quote or backslash", repeated. The old (.*?)
# stopped at the first \" inside a title such as  Rick \"Astley\" , and
# json.loads then crashed with "Unterminated string" (AUDIT-2026-12-17 M1).
_YT_RESULT = re.compile(
    r'"videoRenderer":\{"videoId":"([\w-]{11})".{0,1500}?"title":\{"runs":\[\{"text":"((?:\\.|[^"\\])*)"')
_YT_HEADERS = {
    # A normal browser's headers, so YouTube serves its usual results page.
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
# A module setting (not a literal inside the function) so the tests can point
# it at a local fake YouTube instead of the real site.
_YT_SEARCH_URL = "https://www.youtube.com/results"


def play_youtube(query: str) -> str:
    """Find the first YouTube video for `query` and open it playing in Brave."""
    import urllib3  # already loaded at startup by jarvis/llm.py, so this costs nothing

    from jarvis import net

    # Redirects: the old pool had retries=False, which in urllib3 ALSO means
    # "follow no redirects", so YouTube's occasional 302 back to the results
    # page came back as an error (AUDIT M1). Now up to 3 redirects are followed,
    # and connect/read/other/status stay 0: no retries on a dead connection, as
    # before (a voice command should fail fast, not hang). NOT total=False:
    # urllib3 turns that into redirect=0 too, which was the original bug.
    # Through the shared pool in jarvis/net.py.
    no_retries_but_redirects = urllib3.Retry(total=3, connect=0, read=0, other=0, status=0, redirect=3)
    page = net.get(_YT_SEARCH_URL, fields={"search_query": query}, headers=_YT_HEADERS,
                   timeout=6, retries=no_retries_but_redirects)
    # A redirect AWAY from the results page (e.g. Google's cookie-consent page)
    # has no videos in it: say where it went instead of "found no video".
    if page.redirects:
        landed = urlparse(page.redirects[-1])
        # Must stay on the same site ("" = a relative Location) AND on /results.
        if landed.path != "/results" or landed.netloc not in ("", urlparse(_YT_SEARCH_URL).netloc):
            raise RuntimeError(f"YouTube sent the search for '{query}' to {page.redirects[-1]} "
                               "instead of the results page.")
    match = _YT_RESULT.search(page.text())
    if match is None:
        # Fail loudly: the page layout changed, so the model should say so, not guess.
        raise RuntimeError(f"Found no video in YouTube's results for '{query}' (page layout may have changed).")
    video_id = match.group(1)
    title = json.loads(f'"{match.group(2)}"')  # undo JSON escapes like & in the title
    open_website(f"https://www.youtube.com/watch?v={video_id}")
    return f"Playing on YouTube: {title}"


_KEYS = {"down": 0x28, "pagedown": 0x22, "space": 0x20}
# Reading pace: seconds between Down presses. In Brave one Down moves the
# page ~40 px with its own smooth animation, so these are about 65, 130 and
# 270 px a second: a steady scroll you can read along with. Tested on X in
# Brave 2026-12-19 (Down and PageDown both move the feed).
_READ_SPEEDS = {"slow": 0.6, "normal": 0.3, "fast": 0.15}
# Pages where Down jumps to the NEXT video, so it is pressed every few seconds instead.
_ONE_AT_A_TIME = ("instagram.com/reels", "youtube.com/shorts", "tiktok.com")


def _one_at_a_time(url: str) -> bool:
    """Is this a one-video-at-a-time page (Reels, Shorts, TikTok)?"""
    return any(site in url.lower() for site in _ONE_AT_A_TIME)
_KEYUP = 0x0002
_scroll_stop = threading.Event()
_scroll_thread: threading.Thread | None = None
_front_window_title = front_window_title


def _press(key_code: int) -> None:
    _user32.keybd_event(key_code, 0, 0, 0)
    _user32.keybd_event(key_code, 0, _KEYUP, 0)


def _page_picture() -> bytes:
    """A small grey copy of the middle of the window in front, to see whether the page moved."""
    from jarvis.tools import grab  # not ImageGrab, which froze every thread meanwhile
    from jarvis.tools.screen import _desktop_origin, front_monitor_box

    left, top, right, bottom = front_monitor_box()
    x0, y0 = _desktop_origin()  # the grab below starts at the desktop's top-left, which can be negative
    w, h = right - left, bottom - top
    box = (left - x0 + w // 4, top - y0 + h // 4, right - x0 - w // 4, bottom - y0 - h // 8)  # the middle: the page, not the tab bar
    return grab.true_colours(grab.desktop().crop(box)).convert("L").resize((64, 64)).tobytes()


def _say_not_moving(window: str) -> None:
    """Scrolling runs after the request has ended, so this is shown on the notch, not spoken by the model."""
    text = f"Scrolling isn't moving the {window} page. Click on the page once, then ask me again."
    print(f"[jarvis] autoscroll: {text}")
    from jarvis.voice import indicator

    indicator.set_reply(text)


# Presses before the reading mode checks that the page really moves (~2.4 s at normal speed).
_CHECK_AFTER = 8


def _scroll_loop(window: str, seconds: float, key_code: int, minutes: float, check: bool = False,
                 other: str | None = None) -> None:
    """
    Press the key every `seconds` while the window is in front. check=True
    (reading mode): after the first few presses, make sure the page moved, and
    say so if it didn't, instead of pressing on in silence. other: the word to
    look for instead if no window with `window` in its title turns up in 8 s.
    """
    started = time.monotonic()
    deadline = started + minutes * 60
    presses = 0
    paused = False
    reading = check
    before = None
    while not _scroll_stop.wait(seconds) and time.monotonic() < deadline:
        front = _front_window_title()
        if other and time.monotonic() - started > 8:
            if not presses:
                window = other
            other = None
        # Whole words only: X's token is just "x", which is inside "Excel" and "Explorer" too.
        if re.search(rf"\b{re.escape(window)}\b", front, re.I):
            # You can walk from a feed into Reels while it scrolls. There every
            # press is a whole video, so slow down (looked at every 5th press).
            if reading and presses % 5 == 0 and _one_at_a_time(_front_address()):
                print("[jarvis] autoscroll: these are single videos, slowing down")
                reading = check = False
                seconds = _SECONDS_PER_VIDEO
                continue
            if check and before is None:
                before = _page_picture()
            _press(key_code)
            presses += 1
            paused = False
            if check and presses == _CHECK_AFTER:
                check = False  # once: after that the page may simply have ended
                if _page_picture() == before:
                    _say_not_moving(window)
                    break
        elif not paused:
            print(f"[jarvis] autoscroll paused: '{front}' is in front, not {window}")
            paused = True
    print(f"[jarvis] autoscroll stopped after {presses} presses")


_SECONDS_PER_VIDEO = 10  # when nothing says how long a video is


def _video_rule(seconds: float | None) -> tuple[str, str]:
    """The rule for keep_doing, and what it does in words."""
    if seconds:
        return f"if (every({max(2.0, seconds):g})) next();", f"next video every {max(2.0, seconds):g} seconds"
    return standing.NEXT_VIDEO, "next video when each one ends"


def show_browser(url: str) -> None:
    """Bring the browser window with this page to the front (its newest window if the title doesn't say)."""
    default = _default_browser()
    programs = {default} if default else set(_BROWSERS)
    site = _site_hint(url)
    hwnd = (_find_window(site, program=programs) if site else None) or _find_window("", program=programs)
    if hwnd:
        _bring_to_front(hwnd)


def _front_address() -> str:
    """The address of the page in front, or "" when it isn't a page (or can't be read)."""
    from _ctypes import COMError

    try:
        return uia.page_address(_user32.GetForegroundWindow())
    except (COMError, OSError, RuntimeError, TimeoutError) as e:
        print(f"[jarvis] couldn't read the address of the page ({e})")
        return ""


def autoscroll(window: str = "Instagram", seconds: float | None = None, key: str = "down", minutes: float = 30,
               speed: str | None = None, other: str | None = None) -> str:
    """
    Two ways to scroll while a window is in front:
      speed set ("slow", "normal", "fast"): reading mode, a steady scroll
        through a feed or an article (Down every 0.15-0.6 s).
      speed None: one press every `seconds` (at least 2), for Reels and
        Shorts, where each press is the next video.
    other: see _scroll_loop (open_website uses it; the model isn't told).
    """
    global _scroll_thread
    address = _front_address()
    if standing.active() and _one_at_a_time(address):  # already following them: only the pace changes
        return "Scrolling. " + standing.start(address, *_video_rule(seconds), minutes=minutes, sure=True)
    stop_autoscroll()
    if speed and _one_at_a_time(address):
        speed = None  # one press is a whole video here: never at reading speed
    seconds = seconds or _SECONDS_PER_VIDEO
    if key not in _KEYS:
        return f"Unknown key {key}. Use one of {', '.join(_KEYS)}."
    if speed is not None and speed not in _READ_SPEEDS:
        return f"Unknown speed {speed}. Use one of {', '.join(_READ_SPEEDS)}."
    interval = _READ_SPEEDS[speed] if speed else max(2.0, seconds)
    _scroll_stop.clear()
    _scroll_thread = threading.Thread(
        target=_scroll_loop, args=(window, interval, _KEYS[key], minutes, speed is not None, other), daemon=True
    )
    _scroll_thread.start()
    pace = f"Scrolling at {speed} reading speed" if speed else f"Scrolling every {seconds:g} seconds"
    return f"{pace} while a '{window}' window is in front, for up to {minutes:g} minutes."


def stop_autoscroll() -> str:
    _scroll_stop.set()
    if standing.end():
        return "Stopped scrolling."
    if _scroll_thread and _scroll_thread.is_alive():
        _scroll_thread.join(timeout=2)
        return "Stopped scrolling."
    return "Autoscroll wasn't running."


stop.on_stop(stop_autoscroll)


# --- Opening apps, typing, and key shortcuts (fast Win32 paths) -------------
_apps: dict[str, str] = {}
_app_names: dict[str, str] = {}  # lower case -> as Windows shows it, for the command bar (suggest.py)
_apps_ready = threading.Event()
_GENERIC_APP_WORDS = {"microsoft", "windows", "the", "app", "for"}


def _load_apps() -> None:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
        if out:
            parsed = json.loads(out)
            items = [parsed] if isinstance(parsed, dict) else parsed
            named = [a for a in items if a.get("Name") and a.get("AppID")]
            _apps.update({a["Name"].lower(): a["AppID"] for a in named})
            _app_names.update({a["Name"].lower(): a["Name"] for a in named})
            instant.known_apps.update(_app_names)  # "open <exactly this>" then needs no model
    except Exception as e:
        print(f"[jarvis] failed to index Start-menu apps: {e}")
    finally:
        _apps_ready.set()


# The app list used to load the moment this file was imported, so its
# PowerShell (~2.6 s of CPU) ran during Jarvis's start and slowed it
# (AUDIT-2026-12-17 M2). Now main.py starts it once Jarvis is ready, and
# open_app starts it itself if it is asked before that. The lock and flag
# make sure PowerShell runs only once, whoever asks first.
_apps_started = False
_apps_lock = threading.Lock()


def start_loading_apps(then=None) -> None:
    """
    Load the Start-menu app list in the background (only the first call does
    anything). then: called afterwards on that same thread, with
    {lower-case name: Windows' id of the app} (main.py fetches the icons with it).
    """
    global _apps_started
    with _apps_lock:
        if _apps_started:
            return
        _apps_started = True

    def work() -> None:
        _load_apps()
        if then is not None:
            then(dict(_apps))

    threading.Thread(target=work, daemon=True, name="load-apps").start()


def app_names() -> dict[str, str]:
    """The apps known so far, {lower-case name: name}. Empty until the list has loaded; never waits."""
    return _app_names


def app_id(name: str) -> str:
    """Windows' id of an app, by its exact Start-menu name ("" if there is none)."""
    return _apps.get(name.strip().lower(), "")


def _match_app(name: str) -> str | None:
    """Best Start-menu name for what you said: exact, starts-with, then contains."""
    wanted = name.strip().lower()
    for test in (lambda n: n == wanted, lambda n: n.startswith(wanted), lambda n: wanted in n):
        hits = sorted((n for n in _apps if test(n)), key=len)
        if hits:
            return hits[0]
    return None


def _visible_windows() -> set[int]:
    """Return HWNDs of all currently visible titled top-level windows."""
    handles: set[int] = set()

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def collect(hwnd, _):
        if _user32.GetWindowTextLengthW(hwnd) and _user32.IsWindowVisible(hwnd):
            handles.add(int(hwnd))
        return True

    _user32.EnumWindows(collect, 0)
    return handles


def _program_name(hwnd: int) -> str:
    """Lower-case executable name (e.g. 'gridcraft.exe') owning a window."""
    pid = ctypes.c_ulong()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    try:
        return psutil.Process(pid.value).name().lower()
    except psutil.Error:
        return ""


def _find_window(word: str, program: str | set[str] | None = None, prefer_new: set[int] | None = None,
                 accept_old: bool = True, front_before: int | None = None) -> int | None:
    """
    Find a visible top-level window matching `word` (in title or executable name)
    or belonging to `program`, one executable name or several (empty `word`
    matches any visible window of them). Words match whole: "word" is not in
    "Password".

    If `prefer_new` (the windows there were before a launch) is passed, a new
    matching window wins. An old one is taken at once only if its program is
    exactly the word (code.exe for "code"), or Windows itself has just brought
    it forward (the front window is no longer front_before). A browser tab that
    merely has the word in its title counts only when accept_old is True.
    """
    needle = word.lower()
    # Not next to a letter or digit on either side.
    whole = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
    programs = {program} if isinstance(program, str) else program
    matches: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def check(hwnd, _):
        length = _user32.GetWindowTextLengthW(hwnd)
        if length and _user32.IsWindowVisible(hwnd):
            buffer = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value.lower()
            if programs:
                hit = _program_name(hwnd) in programs and (not needle or bool(whole.search(title)))
            else:
                hit = bool(whole.search(title) or whole.search(_program_name(hwnd).removesuffix(".exe")))
            if hit:
                matches.append(int(hwnd))
        return True

    _user32.EnumWindows(check, 0)
    if not matches:
        return None
    if prefer_new is None:
        return matches[0]
    for h in matches:
        if h not in prefer_new:
            return h
    for h in matches:
        if _program_name(h).removesuffix(".exe") == needle:
            return h
    if accept_old:
        return matches[0]
    front = _user32.GetForegroundWindow()
    return front if front != front_before and front in matches else None


_SW_RESTORE = 9


def _bring_to_front(hwnd: int) -> None:
    front_hwnd = _user32.GetForegroundWindow()
    our_thread = _kernel32.GetCurrentThreadId()
    front_thread = _user32.GetWindowThreadProcessId(front_hwnd, None) if front_hwnd else 0
    attached = False
    if front_thread and front_thread != our_thread:
        attached = bool(_user32.AttachThreadInput(our_thread, front_thread, True))
    try:
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, _SW_RESTORE)
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            _user32.AttachThreadInput(our_thread, front_thread, False)


def open_app(name: str) -> str:
    """Open an app by name and wait (up to 6 s) until its window is in front."""
    start_loading_apps()  # usually already done by main.py after "ready"
    _apps_ready.wait(timeout=30)
    match = _match_app(name)
    if match is None:
        return f"No app called '{name}' in the Start menu."

    before = _visible_windows()
    front_before = _user32.GetForegroundWindow()
    os.startfile("shell:AppsFolder\\" + _apps[match])

    tokens = [w for w in match.split() if w not in _GENERIC_APP_WORDS]
    word = tokens[0] if tokens else match.split()[0]

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        # The new window takes a moment to appear. Only in the last 1.5 s is an
        # older window that just mentions the word good enough.
        hwnd = _find_window(word, prefer_new=before, front_before=front_before,
                            accept_old=time.monotonic() > deadline - 1.5)
        if stop.requested():  # checked after the search, right before taking the front
            return _STOPPED_WAITING
        if hwnd:
            _bring_to_front(hwnd)
            if _user32.GetForegroundWindow() == hwnd:
                return f"Opened {match}; its window ('{_front_window_title()}') is in front."
        time.sleep(0.1)
    raise RuntimeError(f"Started {match}, but couldn't bring its window to the front within 6 s.")


# --- SendInput structs & text/key sending ------------------------------------
class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _U)]


_user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = ctypes.c_uint

_INPUT_KEYBOARD = 1
_KEYEVENTF_UNICODE = 0x0004
_VK_RETURN = 0x0D
_VK_TAB = 0x09


def _send(events: list[_INPUT]) -> None:
    """Press these keys. Raises if Windows took only some of them."""
    if admin.sends_for():
        # An administrator's window throws our keys away while Windows says they
        # arrived (that is how "press F5" in WizTree did nothing, 2027-01-01).
        admin.ensure()
        sent = admin.ask("keys", events=[[e.ki.wVk, e.ki.wScan, e.ki.dwFlags] for e in events])
    else:
        sent = _user32.SendInput(len(events), (_INPUT * len(events))(*events), ctypes.sizeof(_INPUT))
    if sent != len(events):
        raise RuntimeError(f"Windows accepted only {sent} of {len(events)} key events.")


def _build_type_events(text: str) -> list[_INPUT]:
    """
    Build Win32 INPUT events for text: real VK_RETURN / VK_TAB for newlines &
    tabs, and UTF-16LE code units for all other characters (supports emoji
    and surrogate pairs safely without overflowing c_ushort).
    """
    events: list[_INPUT] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for char in normalized:
        if char == "\n":
            for flags in (0, _KEYUP):
                events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(_VK_RETURN, 0, flags, 0, 0)))
        elif char == "\t":
            for flags in (0, _KEYUP):
                events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(_VK_TAB, 0, flags, 0, 0)))
        else:
            raw = char.encode("utf-16-le")
            for idx in range(0, len(raw), 2):
                code_unit = int.from_bytes(raw[idx : idx + 2], "little")
                for flags in (_KEYEVENTF_UNICODE, _KEYEVENTF_UNICODE | _KEYUP):
                    events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(0, code_unit, flags, 0, 0)))
    return events


def typing_lands() -> bool:
    """
    Is there something in front that takes text? Unknown counts as yes: some apps don't say.
    Only asked about in a browser: apps like Claude and Slack put what you type
    in their message box even when something else has the focus.
    """
    from _ctypes import COMError

    if _program_name(_user32.GetForegroundWindow()) not in _BROWSERS:
        return True
    try:
        return uia.focus_takes_text()
    except (COMError, OSError, RuntimeError, TimeoutError, ValueError) as e:
        print(f"[voice] couldn't check for a text field ({e})")
        return True


def is_password_box() -> bool:
    """Would typing land in a password box? Unknown counts as no: some apps don't say what has the focus."""
    from _ctypes import COMError

    try:
        return uia.focus_is_password()
    except (COMError, OSError, RuntimeError, TimeoutError, ValueError) as e:
        print(f"[privacy] couldn't check whether this is a password box ({e})")
        return False


def type_text(text: str) -> str:
    """Type text into whichever window is in front (e.g. right after open_app)."""
    if not text:
        return "Nothing to type."
    if not config.DRY_RUN:
        admin.allow_front()  # may ask you, so before the cursor says "Typing"
    clicking.show_at_focus("Typing")
    if config.DRY_RUN:  # the cursor showed where; type nothing (JARVIS_DRY_RUN)
        shown = text if len(text) <= 60 else text[:57] + "..."
        return f"{DRY_RUN_PREFIX}would type {shown!r} into '{_front_window_title()}'. Nothing was typed."
    # A password box gets text only after your yes to exactly this question: a
    # yes to anything else, or to a box in another window, doesn't count.
    question = f"Shall I type {len(text)} characters into the password box in '{_front_window_title()}'?"
    if is_password_box() and not approval.said_yes_to(question):
        return approval.request(question)
    events = _build_type_events(text)
    _send(events)
    return f"Typed {len(text)} characters into '{_front_window_title()}'."


_VK_MAP = {
    "ctrl": 0x11, "control": 0x11,
    "alt": 0x12, "menu": 0x12,
    "shift": 0x10,
    "win": 0x5B, "windows": 0x5B, "super": 0x5B,
    "enter": 0x0D, "return": 0x0D,
    "esc": 0x1B, "escape": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    "backspace": 0x08, "back": 0x08,
    "del": 0x2E, "delete": 0x2E,
    "insert": 0x2D,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pgup": 0x21,
    "pagedown": 0x22, "pgdn": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


def _parse_key_combo(keys: str) -> list[int]:
    """Parse a shortcut string like 'ctrl+shift+t' into Windows virtual-key codes."""
    parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
    if not parts:
        raise ValueError("Empty key combination.")
    vks: list[int] = []
    for part in parts:
        if part in _VK_MAP:
            vks.append(_VK_MAP[part])
        elif len(part) == 1 and part.isalnum():
            vks.append(ord(part.upper()))
        else:
            raise ValueError(f"Unknown key '{part}' in '{keys}'.")
    return vks


def _build_combo_events(vks: list[int]) -> list[_INPUT]:
    """Modifiers down -> main key down -> main key up -> modifiers up."""
    mods, main = vks[:-1], vks[-1]
    events = [_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, 0, 0, 0, 0)) for vk in mods]
    events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(main, 0, 0, 0, 0)))
    events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(main, 0, _KEYUP, 0, 0)))
    for vk in reversed(mods):
        events.append(_INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, 0, _KEYUP, 0, 0)))
    return events


_LITTLE_SCROLL = 8  # Down or Up presses: about 40 px each in Brave, so roughly a third of a page


def scroll(direction: str, little: bool = False) -> str:
    """
    One page down or up, or about a third of one, in the window in front. Only
    for instant.py ("scroll down", "again"): the model isn't told about it,
    because every tool in its list makes every request longer.
    """
    key = {"down": "down", "up": "up"}[direction] if little else {"down": "pagedown", "up": "pageup"}[direction]
    amount = "a little" if little else "one page"
    if config.DRY_RUN:  # JARVIS_DRY_RUN
        return f"{DRY_RUN_PREFIX}would scroll {direction} {amount} in '{_front_window_title()}'. Nothing was pressed."
    events = _build_combo_events(_parse_key_combo(key)) * (_LITTLE_SCROLL if little else 1)
    _send(events)
    return f"Scrolled {direction} {amount} in '{_front_window_title()}'."


def press_keys(keys: str) -> str:
    """Press a keyboard shortcut or key (e.g. 'ctrl+s', 'alt+tab', 'enter', 'escape')."""
    vks = _parse_key_combo(keys)  # checked even in a dry run: a bad key name fails the same way
    if not config.DRY_RUN:
        admin.allow_front()
    clicking.show_at_focus(keys)
    if config.DRY_RUN:  # the cursor showed where; press nothing (JARVIS_DRY_RUN)
        return f"{DRY_RUN_PREFIX}would press {keys} in '{_front_window_title()}'. Nothing was pressed."
    events = _build_combo_events(vks)
    _send(events)
    return f"Pressed {keys} in '{_front_window_title()}'."


# --- Draw a diagram in Excalidraw ---------------------------------------------
# Jarvis can't draw shapes with the mouse well, but Excalidraw turns Mermaid
# text (a small language for flowcharts) into a real drawing. Before, Jarvis
# copied the Mermaid and asked you to paste it. These are the keys a person
# would press, found by trying them on excalidraw.com (2026-12-16):
#   Ctrl+/       opens the command palette (a search box over every command)
#   "mermaid" + Enter    opens "Mermaid to Excalidraw", with its editor focused
#   Ctrl+A, Ctrl+V       replaces the sample chart with ours (a paste, not
#                        typing, so the editor can't auto-indent our lines)
#   Ctrl+Enter   presses Insert: the drawing lands on the canvas
# Opening the dialog through the menus instead would need clicks found by
# looking at the screen (2-4 s each); keys take well under a second.
_VK_CONTROL, _VK_SLASH, _VK_A, _VK_V = 0x11, 0xBF, 0x41, 0x56  # 0xBF is the "/" key


def _send_keys(*vks: int) -> None:
    """Press one shortcut: all keys down in order, then up in reverse."""
    events = _build_combo_events(list(vks))
    array = (_INPUT * len(events))(*events)
    if _user32.SendInput(len(events), array, ctypes.sizeof(_INPUT)) != len(events):
        raise RuntimeError("Windows refused the key presses.")


def _excalidraw_step(pause: float) -> None:
    """Wait `pause` seconds, then make sure it is still safe to press keys.
    If you pressed Stop, or switched to another window, the next keys would
    land somewhere they shouldn't: stop instead of typing into your work."""
    time.sleep(pause)
    if stop.requested():
        raise RuntimeError("Stopped before the diagram was inserted.")
    title = _front_window_title()
    if "excalidraw" not in title.lower():
        raise RuntimeError(f"Excalidraw is no longer in front ('{title}'), so the diagram was not inserted.")


def draw_in_excalidraw(mermaid: str) -> str:
    """Open Excalidraw and insert a Mermaid diagram onto its canvas."""
    from jarvis.tools.basic import copy_to_clipboard  # here, so desktop.py loads without it

    copy_to_clipboard(mermaid)
    open_website("https://excalidraw.com")
    # The window title shows "excalidraw" as soon as the tab opens, a moment
    # before the page's scripts listen for keys; 1.5 s covers that on this laptop.
    _excalidraw_step(1.5)
    _send_keys(_VK_CONTROL, _VK_SLASH)
    _excalidraw_step(0.4)
    events = _build_type_events("mermaid") + _build_combo_events([_VK_RETURN])
    array = (_INPUT * len(events))(*events)
    if _user32.SendInput(len(events), array, ctypes.sizeof(_INPUT)) != len(events):
        raise RuntimeError("Windows refused the key presses.")
    _excalidraw_step(0.8)  # the dialog opens and focuses its editor
    _send_keys(_VK_CONTROL, _VK_A)
    _send_keys(_VK_CONTROL, _VK_V)
    _excalidraw_step(0.8)  # the preview draws; Insert uses it
    _send_keys(_VK_CONTROL, _VK_RETURN)
    return ("Inserted the diagram in Excalidraw through its Mermaid import (the Mermaid is also on the "
            "clipboard). Not yet checked on screen.")


TOOLS = [
    (
        tool(
            "open_app",
            "Open a Windows app by name (anything in the Start menu: Notepad, Spotify, WhatsApp, "
            "Calculator...). Fast, and waits until its window is in front.",
            {"name": {"type": "string"}},
            ["name"],
        ),
        open_app,
    ),
    (
        tool(
            "type_text",
            "Type text into the window that is in front. To write in an app: open_app, then "
            "type_text, both in the same step. Use \\n for Enter.",
            {"text": {"type": "string"}},
            ["text"],
        ),
        type_text,
    ),
    (
        tool(
            "press_keys",
            "Press a keyboard shortcut or special key into the active window (takes ~5 ms). "
            "Examples: 'ctrl+s', 'ctrl+c', 'ctrl+v', 'ctrl+w', 'alt+tab', 'enter', 'escape', 'f5'.",
            {"keys": {"type": "string", "description": "Key or '+' combo like 'ctrl+s' or 'alt+tab'"}},
            ["keys"],
        ),
        press_keys,
    ),
    (
        tool(
            "new_calendar_event",
            "Open Google Calendar with a new event filled in; the user presses Save. Give the user's local time.",
            {
                "title": {"type": "string"},
                "start": {"type": "string", "description": "'2026-12-20T15:00', or '2026-12-20' for a whole day"},
                "end": {"type": "string", "description": "Same form as start; default one hour (or that day)"},
                "location": {"type": "string"},
                "details": {"type": "string"},
            },
            ["title", "start"],
        ),
        new_calendar_event,
    ),
    (
        tool(
            "open_website",
            "Open a website in the user's main browser (Brave, signed in to his accounts). "
            "Use this for anything he wants to look at, e.g. https://www.instagram.com/reels/. "
            "Set keep_scrolling for any 'scroll for me' request: it starts scrolling in this same call. "
            "Feeds and articles (X, LinkedIn, Reddit, news) scroll steadily at `speed`; Instagram Reels move on "
            "by themselves when each reel ends. It replaces any scrolling already running, so don't "
            "call stop_autoscroll first.",
            {
                "url": {"type": "string"},
                "keep_scrolling": {"type": "boolean"},
                "speed": {"type": "string", "enum": list(_READ_SPEEDS),
                          "description": "Feeds and articles: slow, normal (default) or fast"},
            },
            ["url"],
        ),
        open_website,
    ),
    (
        tool(
            "play_youtube",
            "Play a song or video on YouTube in one step: finds the first result for the query and "
            "opens it playing in Brave. Use whenever the user says YouTube, instead of open_website + click.",
            {"query": {"type": "string", "description": "What to search, e.g. 'I Wonder Kanye West'"}},
            ["query"],
        ),
        play_youtube,
    ),
    (
        tool(
            "draw_in_excalidraw",
            "Draw a diagram in Excalidraw: opens excalidraw.com and inserts the given Mermaid flowchart "
            "onto the canvas by itself. Use for any 'sketch / draw / diagram this in Excalidraw' request, "
            "instead of open_website + copy_to_clipboard.",
            {"mermaid": {"type": "string",
                         "description": "A Mermaid flowchart, e.g. 'flowchart TD\\n  A[Voice] --> B[Whisper]'. "
                                        "Short labels; use <br/> for line breaks inside a box."}},
            ["mermaid"],
        ),
        draw_in_excalidraw,
    ),
    (
        tool(
            "autoscroll",
            "Keep scrolling the page in front for the user, while a window whose title contains `window` "
            "is in front. A feed or article (X, LinkedIn, Reddit, news): set speed, and it scrolls steadily "
            "(\"slowly\" = slow, \"faster\" = fast). Reels already playing: leave speed out; it moves "
            "on when each reel ends, or every `seconds` if the user names a number. Calling it again replaces the running scroll.",
            {
                "window": {"type": "string", "description": "Part of the window title, e.g. X, Instagram or YouTube"},
                "speed": {"type": "string", "enum": list(_READ_SPEEDS),
                          "description": "Reading pace for feeds and articles"},
                "seconds": {"type": "number", "description": "Reels and Shorts, only if the user said a number of seconds"},
                "key": {"type": "string", "enum": ["down", "pagedown", "space"]},
                "minutes": {"type": "number", "description": "Stop after this long (default 30)"},
            },
            [],
        ),
        autoscroll,
    ),
    (
        tool("stop_autoscroll", "Stop the automatic scrolling, or whatever keep_doing keeps up.", {}, []),
        stop_autoscroll,
    ),
]
