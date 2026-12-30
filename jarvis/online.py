"""
online.py: is the internet there, and waiting for it to come back.

Why (2026-12-31): the laptop's Wi-Fi drops for seconds to minutes. A request
sent into such a gap used to hang for up to 18 s, say "Slow connection" and
then give up, although the connection was back a moment later. Now a loss is
noticed (0.1 s when the Wi-Fi disconnects, about 4 s when it stays "connected"
but nothing gets through), Jarvis says so, and the same request is sent again
once the internet is back.

Two checks, because a connection is lost in two ways:
  - has_route(): does Windows have any way out at all? "No" within a
    millisecond when the Wi-Fi is disconnected. Nothing is sent.
  - reachable(): does the model server take a connection? Finds the other
    case: Wi-Fi says "connected", but nothing gets through. ~30 ms when fine.

Only work that is safe to do twice may be repeated after a wait: asking the
model (its tools run after the answer is in) and plain look-ups like the weather.
"""

import socket
import threading
import time
from urllib.parse import urlsplit

from jarvis import config, stop

_server = urlsplit(config.OPENCODE_GO_BASE_URL)
_HOST, _PORT = _server.hostname, _server.port or (443 if _server.scheme == "https" else 80)
# Cloudflare's public addresses (IPv4, IPv6): only to ask Windows for the way there.
_OUTSIDE = ((socket.AF_INET, "1.1.1.1"), (socket.AF_INET6, "2606:4700:4700::1111"))

_PROBE_SECONDS = 1.0   # a connection takes ~30 ms, so after 1 s it isn't slow, it is lost
_DOUBT_AFTER = 1.5     # most answers are in by now: only a slower one is worth a probe
_TICK = 0.1            # how often a wait looks up
WAIT_SECONDS = 120.0   # longer, and you have moved on: doing it then would be a surprise


class Lost(RuntimeError):
    """The internet went away during the work, and it isn't being waited for (or didn't come back)."""


# --- the two checks --------------------------------------------------------------
def has_route() -> bool:
    """Is there a way out? "Connecting" a UDP socket sends nothing: Windows only looks up the way."""
    for family, address in _OUTSIDE:
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect((address, 53))
            return True
        except OSError:
            continue  # no way out over this kind of address: try the other
    return False


def reachable() -> bool:
    """Does the model server take a connection within a second?"""
    if not has_route():
        return False
    done = threading.Event()
    answered = []

    def connect() -> None:
        try:
            socket.create_connection((_HOST, _PORT), timeout=_PROBE_SECONDS).close()
            answered.append(True)
        except OSError:
            pass  # that is the answer: not reachable
        done.set()

    # In a thread of its own: looking up the name can hang for 11 s and takes no time limit.
    threading.Thread(target=connect, daemon=True, name="online-probe").start()
    done.wait(_PROBE_SECONDS + 0.5)
    return bool(answered)


class Watch:
    """
    Tells a slow answer from a lost connection while something waits for one.
    `with Watch() as line:` and then ask line.lost() every so often.
    """

    def __init__(self) -> None:
        self._over = threading.Event()
        self._unreachable = False
        self._no_route = 0

    def __enter__(self) -> "Watch":
        threading.Thread(target=self._probe, daemon=True, name="online-watch").start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()

    def _probe(self) -> None:
        if self._over.wait(_DOUBT_AFTER):
            return  # answered in time, as nearly always: nothing was sent
        failed = 0
        while not self._over.is_set():
            failed = 0 if reachable() else failed + 1
            self._unreachable = failed >= 2  # one lost packet is not a lost connection
            self._over.wait(0.2 if failed else 1.0)

    def lost(self) -> bool:
        self._no_route = 0 if has_route() else self._no_route + 1
        return self._unreachable or self._no_route >= 2


# --- waiting for it to come back ---------------------------------------------------
_tell = None  # lent by brain.ask() for one request; None = nobody is told, so nothing waits
_one_at_a_time = threading.Lock()  # look-ups run side by side: one waits (and tells you), the rest follow


def use(tell) -> None:
    """
    tell(True): the connection is lost; returns whether to wait for it.
    tell(False): it is back. None: never wait (chat.py, a request from elsewhere).
    """
    global _tell
    _tell = tell


def wait_until_back() -> bool:
    """
    True once the internet is back. False when it isn't waited for, when Stop
    was pressed, or when it stayed away for WAIT_SECONDS.
    """
    with _one_at_a_time:
        if reachable():
            return True  # a short gap, or another look-up has just waited for it
        tell = _tell
        if tell is None or not tell(True):
            return False
        print("[online] connection lost: waiting for it")
        started = time.monotonic()
        while time.monotonic() - started < WAIT_SECONDS:
            if stop.requested():
                return False
            if reachable():
                print(f"[online] back after {time.monotonic() - started:.0f} s: carrying on")
                tell(False)
                return True
            time.sleep(0.25)
        print(f"[online] still gone after {WAIT_SECONDS:.0f} s: giving up")
        return False


def look_up(job):
    """
    Run job() (a look-up that is safe to repeat). If the connection is lost
    meanwhile, wait for it and run it once more. Raises Lost if it stays away.
    """
    for again in (True, False):
        box: dict = {}
        done = threading.Event()

        def run(box=box, done=done) -> None:  # this round's own box: a late first try can't fill the second one's
            try:
                box["result"] = job()
            except BaseException as error:  # handed to the caller below
                box["error"] = error
            done.set()

        threading.Thread(target=run, daemon=True, name="look-up").start()
        with Watch() as line:
            while not done.wait(_TICK) and not line.lost():
                if stop.requested():
                    raise Lost("stopped")
        if "result" in box:
            return box["result"]
        if "error" in box and reachable():
            raise box["error"]  # its own problem, not the connection's
        if not again or not wait_until_back():
            raise Lost("there is no internet connection right now")
