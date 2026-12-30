"""
brave.py: a direct line into the owner's own running browser (their tabs, their
logins), with no extension and no helper program in between.

Brave and Chrome have a switch for this at brave://inspect/#remote-debugging.
With it on, the browser listens on this laptop only, and writes the door number
(the "port") in a small file, DevToolsActivePort. Jarvis connects to that door
and speaks CDP, the Chrome DevTools Protocol: short JSON messages such as "open
a tab" or "run this JavaScript in that tab". The browser asks the owner to click
Allow for each new connection, so Jarvis opens ONE and keeps it.

Why not OpenCode Browse, which did this before (measured 2026-12-31):
  - a button press took 24 ms to 1.9 s there, 2 ms here; a new tab 750 ms, 90 ms here;
  - closing its "debugging this browser" bar cut it off in the middle of a request;
  - it only reached tabs it had opened itself, never the one you are looking at;
  - it ran one script at a time, so two searches had to queue.

This file only knows tabs and scripts. What Jarvis does with them is in
browse.py (searching, using a site) and standing.py (rules that keep running).
"""

import concurrent.futures
import contextlib
import itertools
import json
import threading
import time
from pathlib import Path

from jarvis import config, stop

HOW_TO_ALLOW = ("Jarvis can't get into the browser. Tell the user: open brave://inspect/#remote-debugging, turn on "
                "'Allow remote debugging for this browser instance', and click Allow when the browser asks.")
CLOSED = ("Not done: the user's browser is closed, or its remote debugging switch is off. Open the browser with "
          "open_website, then try again. If that doesn't help: " + HOW_TO_ALLOW)
STOPPED = "Stopped by the user; the script may have run part way."
_ALLOW_WAIT = 25.0  # seconds a request waits for the owner to click Allow
_ALLOW_OPEN = 600.0  # the question itself may stay open longer: a late click still counts
_REPLY = 10.0  # seconds for a plain order (open, close, list); each takes a few ms


class ScriptError(RuntimeError):
    """The JavaScript itself failed. The text can hold words of the page."""


class Moved(RuntimeError):
    """The page went to another address while the script ran, which ends any script in it."""


class _Line:
    """
    One open connection. Any thread may use it: each message carries a number,
    the browser repeats that number in its answer, and one reading thread hands
    every answer to whoever waits for it. So requests can overlap freely.
    """

    def __init__(self, socket) -> None:
        self._socket = socket
        self._numbers = itertools.count(1)
        self._waiting: dict[int, concurrent.futures.Future] = {}
        self._lock = threading.Lock()  # guards _waiting, _sessions and closed
        self._sessions: dict[str, str] = {}  # tab -> the name of our talk with it
        self.closed = False
        threading.Thread(target=self._read, daemon=True, name="brave-read").start()

    def send(self, method: str, session: str | None = None, **params) -> concurrent.futures.Future:
        """Send one order. Returns at once; the answer arrives in the future."""
        answer: concurrent.futures.Future = concurrent.futures.Future()
        number = next(self._numbers)
        with self._lock:
            if self.closed:
                raise ConnectionError("the browser closed the connection")
            self._waiting[number] = answer
        message = {"id": number, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        self._socket.send(json.dumps(message))
        return answer

    def ask(self, method: str, session: str | None = None, timeout: float = _REPLY, **params) -> dict:
        return self.send(method, session, **params).result(timeout)

    def session(self, tab: str) -> str:
        """Our talk with this tab; started the first time."""
        with self._lock:
            known = self._sessions.get(tab)
        if known:
            return known
        # flatten: every tab talks over this one connection, instead of one each.
        name = self.ask("Target.attachToTarget", targetId=tab, flatten=True)["sessionId"]
        with self._lock:
            return self._sessions.setdefault(tab, name)

    def _read(self) -> None:
        try:
            for raw in self._socket:
                message = json.loads(raw)
                if "id" in message:
                    with self._lock:
                        answer = self._waiting.pop(message["id"], None)
                    if answer is None or not answer.set_running_or_notify_cancel():
                        continue  # nobody waits for it any more
                    if "error" in message:
                        answer.set_exception(RuntimeError(message["error"].get("message", "unknown error")))
                    else:
                        answer.set_result(message["result"])
                elif message.get("method") == "Target.detachedFromTarget":  # that tab was closed
                    gone = message["params"].get("sessionId")
                    with self._lock:
                        self._sessions = {tab: name for tab, name in self._sessions.items() if name != gone}
        except Exception as e:  # noqa: BLE001 - this thread has no caller; whoever waits is told below
            print(f"[brave] the connection broke: {type(e).__name__}: {e}")
        with self._lock:
            self.closed = True
            left, self._waiting = list(self._waiting.values()), {}
        for answer in left:
            if answer.set_running_or_notify_cancel():
                answer.set_exception(ConnectionError("the browser closed the connection"))
        print("[brave] disconnected")


# --- connecting --------------------------------------------------------------------
_line: _Line | None = None
_connecting: concurrent.futures.Future | None = None
_connect_lock = threading.Lock()


def _door() -> str:
    """Where the browser listens, from the file it writes when the switch is on."""
    file = Path(config.BROWSER_DATA) / "DevToolsActivePort"
    try:
        port, path = file.read_text(encoding="ascii").split()
    except (OSError, ValueError):  # no file, or not finished writing it
        raise RuntimeError(HOW_TO_ALLOW) from None
    return f"ws://127.0.0.1:{int(port)}{path}"


def _dial(done: concurrent.futures.Future) -> None:
    """Connect (on a thread of its own: it takes as long as the owner needs to click Allow)."""
    global _line, _connecting
    try:
        begun = time.monotonic()
        door = _door()
        # Imported here: 90 ms that the start of Jarvis shouldn't pay.
        from websockets.sync.client import connect

        # No pings: after the laptop sleeps, a late one would hang up, and the
        # owner would have to click Allow again. No size limit: a page's text can be long.
        line = _Line(connect(door, open_timeout=_ALLOW_OPEN, ping_interval=None, max_size=None, proxy=None))
        print(f"[brave] connected in {time.monotonic() - begun:.1f}s")
        with _connect_lock:
            _line, _connecting = line, None
        done.set_result(line)
        threading.Thread(target=_close_notice, args=(line,), daemon=True, name="brave-notice").start()
    except Exception as e:  # noqa: BLE001 - handed to whoever waits
        with _connect_lock:
            _connecting = None
        if isinstance(e, RuntimeError):
            done.set_exception(e)
        elif isinstance(e, ConnectionRefusedError):  # the file is still there from last time
            done.set_exception(RuntimeError(CLOSED))
        else:  # most likely the owner clicked no
            print(f"[brave] couldn't connect: {type(e).__name__}: {e}")
            done.set_exception(RuntimeError(HOW_TO_ALLOW))


def _close_notice(line: _Line) -> None:
    """
    Close the bar "being controlled by automated test software", as the owner
    asked (2026-12-31). Its cross only hides the bar; the line stays open. The
    browser shows it again, and asks Allow again, when another program connects.
    """
    from _ctypes import COMError

    from jarvis.tools import desktop, uia

    browser = desktop._default_browser()
    until = time.monotonic() + 8  # it appears a moment after the click on Allow
    while time.monotonic() < until and not line.closed:
        try:
            for window in desktop._titles({browser} if browser else set(desktop._BROWSERS)):
                if uia.close_bar(window, "controlled by automated test software"):
                    print("[brave] closed the notice bar")
                    return
        except (COMError, OSError, RuntimeError) as e:  # OSError: also a timeout
            print(f"[brave] couldn't close the notice bar: {e}")
            return
        time.sleep(0.3)
    print("[brave] no notice bar found to close")


def _start_dialing() -> concurrent.futures.Future:
    """Begin to connect, or join the attempt that is already going."""
    global _connecting
    with _connect_lock:
        if _line is not None and not _line.closed:
            ready: concurrent.futures.Future = concurrent.futures.Future()
            ready.set_result(_line)
            return ready
        if _connecting is None:
            _connecting = concurrent.futures.Future()
            threading.Thread(target=_dial, args=(_connecting,), daemon=True, name="brave-connect").start()
        return _connecting


def _get_line() -> _Line:
    """The open connection. Waits a while for the owner's click if there is none yet."""
    if _line is not None and not _line.closed:
        return _line
    dialing = _start_dialing()
    try:
        return dialing.result(2.5)  # a closed browser is known after 2 s
    except concurrent.futures.TimeoutError:
        pass
    # Still not in: the browser is showing its question.
    from jarvis.voice import indicator

    print("[brave] waiting for the owner to click Allow")
    indicator.set_reply("Click Allow in Brave, so I can use it.")
    deadline = time.monotonic() + _ALLOW_WAIT
    while time.monotonic() < deadline and not stop.requested():
        try:
            return dialing.result(0.1)
        except concurrent.futures.TimeoutError:
            continue
    raise RuntimeError(STOPPED if stop.requested() else
                       "Not done: the browser is waiting for the user to click Allow. Tell them to click it and ask again.")


def warm_up() -> None:
    """
    Connect in the background as soon as the browser can be reached, now or when
    it is next started. So the browser asks its question then, not in the middle
    of a request. Each browser start is tried once: a "no" is not asked again
    until something needs the browser.
    """

    def run() -> None:
        tried = None
        while True:
            try:
                door = _door()
            except RuntimeError:
                door = None  # the switch is off, or the browser never ran
            if door and door != tried and (_line is None or _line.closed):
                tried = door
                try:
                    _start_dialing().result(_ALLOW_OPEN)
                except (RuntimeError, concurrent.futures.TimeoutError):
                    pass  # already in the log; the next request asks again
            time.sleep(3)  # reading one tiny file

    threading.Thread(target=run, daemon=True, name="brave-warmup").start()


# --- Stop ----------------------------------------------------------------------------
class _Run:
    """Something the browser is busy with, so Stop can end the wait for it."""

    def __init__(self, always: bool) -> None:
        self.always = always
        self.stopped = threading.Event()
        self.answer: concurrent.futures.Future | None = None

    def wait(self, line: _Line, timeout: float, method: str, session: str, **params) -> dict:
        """Send the order and wait. Raises CancelledError when Stop is pressed."""
        if self.stopped.is_set():
            raise RuntimeError(STOPPED)  # pressed while connecting: never sent
        self.answer = answer = line.send(method, session, **params)
        if self.stopped.is_set():  # pressed between the last two lines
            answer.cancel()
        try:
            return answer.result(timeout)
        finally:
            answer.cancel()  # does nothing if it is done; else nobody waits for it any more


_runs: set[_Run] = set()
_runs_lock = threading.Lock()


@contextlib.contextmanager
def _stoppable(always: bool = False):
    """
    Known to Stop BEFORE connecting: that can take a while, and the Stop flag is
    cleared half a second after the press. always: Stop doesn't end this one.
    """
    this = _Run(always)
    with _runs_lock:
        _runs.add(this)
    try:
        if stop.requested() and not always:
            raise RuntimeError(STOPPED)
        yield this
    finally:
        with _runs_lock:
            _runs.discard(this)


def _stop_scripts() -> None:
    with _runs_lock:
        runs = [run for run in _runs if not run.always]
    for run in runs:
        run.stopped.set()
        if run.answer is not None:
            run.answer.cancel()


stop.on_stop(_stop_scripts)


# --- tabs --------------------------------------------------------------------------
def tabs() -> list[dict]:
    """Every open page: {"targetId", "url", "title", ...}."""
    return [t for t in _get_line().ask("Target.getTargets")["targetInfos"] if t["type"] == "page"]


def open_tab(url: str, hidden: bool = False) -> str:
    """
    Open the address in a new tab. Returns the tab once the page has begun to
    arrive. hidden: a tab that never shows in the browser, for looking things up.
    """
    line = _get_line()
    # Empty first, then sent to the address: that way the answer says when the
    # new page is there, and why if it isn't ("no such site").
    tab = line.ask("Target.createTarget", url="about:blank", background=hidden, hidden=hidden)["targetId"]
    try:
        go(tab, url)
    except Exception:
        close(tab)  # don't leave an empty tab behind
        raise
    return tab


def go(tab: str, url: str, timeout: float = 20) -> None:
    """Send the tab to an address. Returns once the page has begun to arrive."""
    with _stoppable() as this:
        line = _get_line()
        try:
            failed = this.wait(line, timeout, "Page.navigate", line.session(tab), url=url).get("errorText")
        except concurrent.futures.CancelledError:
            raise RuntimeError(STOPPED) from None
        except concurrent.futures.TimeoutError:
            raise RuntimeError(f"The page didn't answer within {timeout:.0f} s.") from None
    # ERR_ABORTED: the page became a download, or sent itself elsewhere. Not a failure.
    if failed and failed != "net::ERR_ABORTED":
        raise RuntimeError(f"The page didn't open: {failed}")


def show(tab: str) -> None:
    """Make it the tab in front in its window (raising the window is desktop.show_browser)."""
    _get_line().ask("Target.activateTarget", targetId=tab)


def close(tab: str) -> None:
    try:
        _get_line().ask("Target.closeTarget", targetId=tab)
    except (RuntimeError, OSError, concurrent.futures.TimeoutError) as e:
        print(f"[brave] couldn't close a tab (closed already?): {e}")


# --- scripts -----------------------------------------------------------------------
# Wrapped round every script. A script can't be taken back once it runs, and one
# that waits inside a page would go on after Stop. So its own timers (every wait
# is one) only fire while __jarvisRun still holds this script's number; changing
# the number freezes it for good.
_WRAP = """(async (__a) => {
  const __n = window.__jarvisRun = %(number)d;
  const setTimeout = (f, ms, ...rest) => window.setTimeout(() => { if (window.__jarvisRun === __n) f(...rest); }, ms);
  const setInterval = (f, ms, ...rest) => { const t = window.setInterval(() => { if (window.__jarvisRun === __n) f(...rest); else clearInterval(t); }, ms); return t; };
  const requestAnimationFrame = (f) => window.requestAnimationFrame((t) => { if (window.__jarvisRun === __n) f(t); });
  return await (%(function)s)(__a);
})(%(argument)s)"""
_numbers = itertools.count(int(time.time() * 1000))  # unique also after a restart of Jarvis

# What the browser says when a page left while a script was in it.
_LEFT = ("Inspected target navigated or closed", "Execution context was destroyed", "Cannot find context",
         "Cannot find default execution context", "Promise was collected")


def run(tab: str, function: str, argument=None, timeout: float = 20, own_timers: bool = True, always: bool = False):
    """
    Run a JavaScript function in the page and return what it returns (plain data).

      function    its source: "(a) => document.title" or "async (a) => {...}"
      argument    handed to it (plain data)
      own_timers  False for a script that leaves something running on purpose (standing.py)
      always      also while Stop is pressed: for cleaning up

    Raises ScriptError (the JavaScript failed), Moved (the page left), or
    RuntimeError. A script is never sent twice: it may already have pressed something.
    """
    with _stoppable(always) as this:
        line = _get_line()
        session = line.session(tab)
        text = json.dumps(argument)
        code = (_WRAP % {"number": next(_numbers), "function": function, "argument": text} if own_timers
                else f"({function})({text})")
        try:
            # userGesture: counts as the owner's own click, or the page may refuse
            # to play sound or open a window.
            found = this.wait(line, timeout, "Runtime.evaluate", session, expression=code, awaitPromise=True,
                              returnByValue=True, userGesture=True)
        except concurrent.futures.CancelledError:
            _freeze(line, session)
            raise RuntimeError(STOPPED) from None
        except concurrent.futures.TimeoutError:
            _freeze(line, session)
            raise RuntimeError(f"The script was still busy after {timeout:.0f} s and was stopped. It may have run "
                               "part way: check the page before trying again.") from None
        except ConnectionError:
            raise RuntimeError("The browser closed the connection while the script ran. It may have run part way: "
                               "check the page before trying again.") from None
        except RuntimeError as e:
            if any(words in str(e) for words in _LEFT):
                raise Moved("the page went to another address") from None
            raise
    if (error := found.get("exceptionDetails")) is not None:
        thrown = error.get("exception", {})
        # description is "TypeError: ..." and then the stack; a thrown text has only a value.
        raise ScriptError(str(thrown.get("description") or thrown.get("value") or error.get("text")))
    return found["result"].get("value")


def typo(tab: str, function: str) -> str | None:
    """
    The mistake that keeps this JavaScript from being read at all ("SyntaxError:
    ..."), or None. It is only read, never run, so the answer holds no words of the page.
    """
    line = _get_line()
    session = line.session(tab)
    line.ask("Runtime.enable", session)  # only this order needs it; off again, or the page's log comes in too
    try:
        found = line.ask("Runtime.compileScript", session, expression=f"({function})", sourceURL="",
                         persistScript=False).get("exceptionDetails")
    finally:
        line.ask("Runtime.disable", session)
    return found["exception"]["description"].partition("\n")[0] if found else None


def _freeze(line: _Line, session: str) -> None:
    """End a script that is still in the page: what it computes right now, and whatever it is waiting to do."""
    try:
        line.send("Runtime.terminateExecution", session)
        line.send("Runtime.evaluate", session, expression="window.__jarvisRun = 0")
        print("[brave] script stopped")
    except (ConnectionError, OSError) as e:
        print(f"[brave] couldn't stop the script: {e}")
