"""
browse.py: web search and browser use through OpenCode Browse, which drives
the owner's REAL browser (their tabs, extensions and logins).

Why Browse:
- Searching from Python got blocked (2026-12-08): DuckDuckGo bot check,
  Google "unusual traffic" page in a separate headless Chrome, junk Bing RSS.
  Google in his own browser answered normally and accurately.
- It replaces agent-browser, which ran its own empty Chrome with no logins.

How it connects: Browse is an MCP server (`browse.exe mcp`) over stdio.
Starting it takes ~4 s, so we start it once in a dedicated asyncio thread
protected by an async lock and automatically reconnect once if the pipe dies.
"""

import asyncio
import concurrent.futures
import json
import threading
import time
from pathlib import Path

from jarvis import config, stop
from jarvis.tools.schema import tool

_BROWSE_EXE = Path.home() / ".local" / "bin" / "browse.exe"
if not _BROWSE_EXE.exists():
    raise SystemExit(f"JARVIS_ALLOW_DESKTOP is on but OpenCode Browse is not installed ({_BROWSE_EXE}).")

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True, name="browse-mcp").start()
# Scripts waiting for the open connection; None while there is no connection.
_requests: asyncio.Queue | None = None
_server_task: asyncio.Task | None = None
_connect_lock: asyncio.Lock | None = None
_JS_ERR_PREFIX = "__BROWSE_JS_ERROR__:"
# Scripts we are waiting on (connecting, queued or running). Stop cancels them
# all. _pending and _requests are only touched on the Browse thread (_loop);
# other threads ask it to with call_soon_threadsafe. With one thread doing all
# the changes, no two can collide, so no lock is needed (AUDIT-2026-12-17 M6).
_pending: set[concurrent.futures.Future] = set()
_REPLY_MARGIN = 15  # seconds allowed on top of a script's own timeout for the answer to come back
_QUEUE_LIMIT = 600  # seconds a script may wait for its turn; only reached if something is badly stuck
_STOPPED = "Stopped by the user; the script may have run part way."
_NEVER_STARTED = "Browse lost its connection before this script started. It never started, so it is safe to try again."


async def _call(session, code: str, timeout_ms: int, reply: concurrent.futures.Future,
                tab: str | None = None) -> None:
    """
    Run one script and put its result in `reply`. If `reply` is cancelled
    first (you pressed Stop), tell Browse to end the script.

    Why a message: giving up on our side only stops the WAITING. On
    2026-12-16 a 2048 script stayed alive for 42 s after Stop. MCP has a
    "cancelled" notice for this; measured the same day, Browse runs nothing
    more after it (dropping the connection let the script go on for 2 s).
    The script's tab stays open, so you keep what was on it; Browse closes
    unused tabs by itself.
    """
    from mcp import types

    settled = asyncio.Event()
    reply.add_done_callback(lambda _f: _loop.call_soon_threadsafe(settled.set))
    # The notice names the request by its number. The library has no public
    # way to ask for it; this is the number its next request will use.
    request_id = session._request_id
    args = {"code": code, "timeoutMs": timeout_ms}
    if tab is not None:
        args["tab"] = tab  # run in this named tab (a shown one) instead of a new background tab
    call = asyncio.create_task(session.call_tool("execute", args))
    stopped = asyncio.create_task(settled.wait())
    try:
        await asyncio.wait({call, stopped}, return_when=asyncio.FIRST_COMPLETED)
        if reply.cancelled():
            await session.send_notification(types.ClientNotification(types.CancelledNotification(
                method="notifications/cancelled",
                params=types.CancelledNotificationParams(requestId=request_id, reason="the user pressed Stop"))))
            print("[browse] script cancelled")
            return
        reply.set_result(await call)
    finally:
        call.cancel()  # does nothing if it already finished
        stopped.cancel()


def _cancel_scripts() -> None:
    """Stop was pressed: cancel every script. Done on the Browse thread, the
    only one that fills in replies, so the two can't collide."""

    def cancel() -> None:
        for reply in list(_pending):
            reply.cancel()

    _loop.call_soon_threadsafe(cancel)


stop.on_stop(_cancel_scripts)


async def _serve(ready: asyncio.Future) -> None:
    """Open the MCP connection, then process queued scripts until it breaks."""
    global _requests
    _requests = scripts = asyncio.Queue()
    # Imported here, not at the top: the MCP library costs about 0.3 s to
    # import, and Browse now connects only after Jarvis is ready, so this
    # keeps that cost off startup.
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from mcp.client.stdio import get_default_environment

    # The MCP library passes the server only a few basic variables (PATH,
    # USERPROFILE...). If this `browse mcp` is the one that starts the relay,
    # the relay must still allow raising a tab to the front, or shown tabs
    # would stay hidden (Browse blocks Page.bringToFront by default). The same
    # variable is also set for the user (setx), for relays other agents start.
    env = get_default_environment() | {"OPENCODE_BROWSER_ALLOW_FOREGROUND": "1"}
    params = StdioServerParameters(command=str(_BROWSE_EXE), args=["mcp"], env=env)
    log_path = Path(__file__).resolve().parents[2] / "data" / "browse.log"
    config.rotate_log(log_path)
    with open(log_path, "a", encoding="utf-8") as errlog:
        try:
            async with stdio_client(params, errlog=errlog) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                ready.set_result(True)
                while True:
                    code, timeout_ms, reply, tab = await scripts.get()
                    if reply.cancelled():
                        continue  # stopped while it waited its turn: never start it
                    reply.started.set()  # its turn: the caller's timeout clock starts now
                    try:
                        await _call(session, code, timeout_ms, reply, tab)
                    except BaseException as e:  # also when _reset_connection cancels this task
                        if not reply.done():
                            reply.set_exception(e if isinstance(e, Exception) else ConnectionError("connection closed"))
                        # The connection most likely died: always leave, so the next
                        # call opens a new one. (It used to stay when more scripts
                        # were waiting, and sent those down the dead connection.)
                        raise
        except Exception as e:
            if not ready.done():
                ready.set_exception(e)
            raise
        finally:
            # Nobody reads this queue any more: answer whoever still waits in
            # it now, instead of leaving them to time out 60 s later.
            _requests = None
            while not scripts.empty():
                _code, _timeout, waiting, _tab = scripts.get_nowait()
                if not waiting.done():
                    waiting.set_exception(RuntimeError(_NEVER_STARTED))


async def _ensure_connected() -> None:
    """Serialize connection startup so warm_up() and _execute() never race."""
    global _server_task, _connect_lock
    if _connect_lock is None:
        _connect_lock = asyncio.Lock()
    async with _connect_lock:
        if _server_task is not None and not _server_task.done():
            return
        ready = asyncio.get_running_loop().create_future()
        _server_task = asyncio.get_running_loop().create_task(_serve(ready))

        def ended(task: asyncio.Task) -> None:
            # It ended before it was ever ready (a missing library, a log file
            # it can't open): say so now instead of after the 30 s timeout.
            if not ready.done():
                error = None if task.cancelled() else task.exception()
                ready.set_exception(error if isinstance(error, Exception) else ConnectionError("Browse did not start"))

        _server_task.add_done_callback(ended)
        await ready


async def _reset_connection() -> None:
    """Cancel a broken server task so the next _ensure_connected() starts fresh."""
    global _server_task, _connect_lock
    if _connect_lock is None:
        _connect_lock = asyncio.Lock()
    async with _connect_lock:
        if _server_task is not None and not _server_task.done():
            _server_task.cancel()
            try:
                await _server_task
            except BaseException:
                pass
        _server_task = None


def _connect() -> None:
    asyncio.run_coroutine_threadsafe(_ensure_connected(), _loop).result(timeout=30)


def _enqueue(code: str, timeout_ms: int, reply: concurrent.futures.Future, tab: str | None = None) -> None:
    """Hand a script to the open connection. Runs on the Browse thread, so it
    always sees the CURRENT queue, also when the connection was just replaced."""
    if reply.cancelled():
        return  # you pressed Stop while we were connecting
    if _requests is None:
        reply.set_exception(RuntimeError(_NEVER_STARTED))
    else:
        _requests.put_nowait((code, timeout_ms, reply, tab))


def _run_once(code: str, timeout_s: float, reply: concurrent.futures.Future, tab: str | None = None) -> str:
    # Only one script runs at a time, so this one may wait in the queue. That wait
    # must not count against its timeout: it used to, and timing out drops the
    # connection, which killed the script that WAS running.
    reply.started = threading.Event()
    reply.add_done_callback(lambda done: done.started.set())  # failed or stopped while queued: wake up too
    _loop.call_soon_threadsafe(_enqueue, code, int(timeout_s * 1000), reply, tab)
    if not reply.started.wait(_QUEUE_LIMIT):
        reply.cancel()  # so it never runs later; the connection and the running script are left alone
        raise RuntimeError(_NEVER_STARTED)
    result = reply.result(timeout=timeout_s + _REPLY_MARGIN)
    text = "\n".join(getattr(part, "text", "") for part in result.content)
    if result.isError:
        raise RuntimeError(f"Browse: {text[:600]}")
    if _JS_ERR_PREFIX in text:
        msg = text.split(_JS_ERR_PREFIX, 1)[1].strip()
        raise RuntimeError(f"Browse script error: {msg[:800]}")
    return text[:6000]


def _execute(code: str, timeout_s: float = 45, tab: str | None = None) -> str:
    """
    Run one Browse script. Only CONNECTING is retried, never the script.

    Once a script has been sent we cannot tell whether it ran: a timeout or
    a dropped connection can happen after it already clicked or typed
    something. Running it again could click "Send" twice, so a failure
    after sending is reported to the model instead of retried.
    """
    reply: concurrent.futures.Future = concurrent.futures.Future()
    # Registered BEFORE connecting (0.8 s, up to ~4 s on a busy laptop): a Stop in that time cancels `reply`
    # for good. The Stop flag can't do that job, because it is cleared half a
    # second after you press, and the script then ran anyway.
    _loop.call_soon_threadsafe(_pending.add, reply)
    try:
        if stop.requested():  # pressed just before we registered
            raise RuntimeError(_STOPPED)
        return _connect_and_run(code, timeout_s, reply, tab)
    finally:
        _loop.call_soon_threadsafe(_pending.discard, reply)


def _connect_and_run(code: str, timeout_s: float, reply: concurrent.futures.Future, tab: str | None = None) -> str:
    """The body of _execute (see there)."""
    try:
        _connect()
    except Exception as first_err:  # nothing was sent yet: safe to retry
        print(f"[browse] connection hiccup ({first_err}), reconnecting once...")
        asyncio.run_coroutine_threadsafe(_reset_connection(), _loop).result(timeout=10)
        _connect()
    try:
        return _run_once(code, timeout_s, reply, tab)
    except concurrent.futures.CancelledError:
        raise RuntimeError(_STOPPED) from None
    except RuntimeError:
        raise  # real JS or Browse tool error: report straight to the model
    except Exception as e:  # timeout or the connection died mid-script
        # Drop the connection so the NEXT call starts fresh, but do not re-run.
        asyncio.run_coroutine_threadsafe(_reset_connection(), _loop).result(timeout=10)
        raise RuntimeError(
            f"Browse stopped answering while the script ran ({type(e).__name__}: {e}). "
            "It may have run part way, so it was not run again. Check the page before retrying."
        ) from e


def warm_up() -> None:
    """Connect in the background at startup, so the first search skips the ~4 s start."""

    def run() -> None:
        try:
            asyncio.run_coroutine_threadsafe(_ensure_connected(), _loop).result(timeout=30)
        except Exception as e:
            print(f"[jarvis] browse warm-up failed: {e}")

    threading.Thread(target=run, daemon=True, name="browse-warmup").start()


# --- the tools ---------------------------------------------------------------
# domcontentloaded + explicit selector wait cuts 2-4 s off full page load,
# and try/finally guarantees the background tab closes even on timeout.
_SEARCH = """
try {
  await page.goto("https://www.google.com/search?hl=en&gl=in&q=" + encodeURIComponent(%s), {
    waitUntil: "domcontentloaded",
    timeout: 20000
  });
  await page.waitForSelector("#rso, #search", { timeout: 8000 }).catch(() => {});
  const results = await page.evaluate(() =>
    [...document.querySelectorAll("#search a h3")].slice(0, 6)
      .map(h => h.innerText + " | " + (h.closest("a")?.href || ""))
  );
  const text = await page.evaluate(() =>
    (document.querySelector("#rso") || document.body).innerText.slice(0, 2800)
  );
  return { results, text };
} finally {
  await page.close().catch(() => {});
}
"""


def web_search(query: str) -> str:
    return _execute(_SEARCH % json.dumps(query))


# Browse says this in its result when the relay refuses to raise a tab
# (OPENCODE_BROWSER_ALLOW_FOREGROUND is not set where the relay started).
_FOREGROUND_BLOCKED = "browse blocked Page.bringToFront"


def _wrap(code: str, show: bool) -> str:
    """The model's script inside try/catch, so a JS error comes back as text.
    Shown: raise the tab first, so the user watches it work, and leave it open.
    Background: close the tab at the end, whatever happens."""
    return (
        ("await page.bringToFront();\n" if show else "")
        + "try {\n"
        "  const __res = await (async () => {\n"
        f"{code}\n"
        "  })();\n"
        "  return __res === undefined ? '(script ran with no return value)' : __res;\n"
        "} catch (__err) {\n"
        # The message first, then the stack. Browse's script engine leaves the
        # message OUT of err.stack (V8 puts it in), so returning the stack alone
        # gave the model "at makeError (...)" with no reason, and it could not
        # fix its script (2026-12-16, three failed 2048 rounds in a row).
        "  const __msg = String(__err);\n"
        "  const __stack = (__err && __err.stack) || '';\n"
        f"  return {json.dumps(_JS_ERR_PREFIX + ' ')} + (__stack.startsWith(__msg) ? __stack : __msg + '\\n' + __stack);\n"
        "}"
        + ("" if show else " finally {\n  await page.close().catch(() => {});\n}")
    )


def use_browser(code: str, background: bool = False) -> str:
    """
    Run the model's script in the owner's browser.

    Shown (the default, the owner's wish on 2026-12-17): a new tab in their
    own Brave window comes to the front, they watch the script work, and the
    tab stays open afterwards. It is opened first with a name and keepOpen,
    because Browse closes agent tabs after 10 idle minutes, which would close
    a page they are reading. background=True: the old way, a hidden tab that
    closes when the script ends (only when they ask for it).
    """
    if background:
        return _execute(_wrap(code, show=False), timeout_s=60)
    # A fresh name each time: opening a name that already exists returns that
    # old tab instead of a new one.
    tab = f"jarvis-{time.time_ns() // 1_000_000}"
    _execute(f"await browse.tabs({{action: 'new', id: {json.dumps(tab)}, keepOpen: true}}); return 'opened';",
             timeout_s=20)
    result = _execute(_wrap(code, show=True), timeout_s=60, tab=tab)
    if _FOREGROUND_BLOCKED in result:
        # The script ran; only the raising failed. Say so loudly, don't hide it.
        print("[browse] the relay refused to raise the tab: OPENCODE_BROWSER_ALLOW_FOREGROUND is off")
        result += ("\n(Note: the tab stayed hidden because Browse's relay doesn't allow raising tabs; "
                   "tell the user to run `browse restart` in a terminal where OPENCODE_BROWSER_ALLOW_FOREGROUND=1.)")
    return result


TOOLS = [
    (
        tool(
            "web_search",
            "Search Google (in the user's own browser, in the background). Use it for anything current or "
            "factual you aren't sure of: news, prices, scores, how-tos, places, people, companies. "
            "Returns the top results and the results page text, which usually holds the answer. "
            "For details, read_webpage the best link.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        web_search,
    ),
    (
        tool(
            "use_browser",
            "Do something on a website in the user's real browser, where they are signed in (Gmail, LinkedIn, "
            "shopping sites...). It opens as a new tab in front of the user, who watches it work, and the "
            "tab stays open afterwards. Set background=true only when the user asks for it to happen in the "
            "background. `code` is JavaScript run with a Playwright-style `page`: "
            "start with `await page.goto(url)`, read with `await page.evaluate(() => document.body.innerText.slice(0, 4000))`, "
            "act with `await page.getByRole('button', {name: 'Search'}).click()` or `await page.getByLabel('Email').fill('x')`, "
            "and `return` what you need. No require/fetch/fs. "
            "The script itself runs OUTSIDE the page: `document` and `window` exist only inside a "
            "`page.evaluate(() => ...)` callback, and values passed into it must be plain JSON (no functions). "
            "Never send, post, delete, buy or submit without the user's yes. "
            "It opens its own tab: never call open_website for the same page first. "
            "To just show him a page, use open_website instead.",
            {"code": {"type": "string", "description": "The script body (it runs inside an async function)"},
             "background": {"type": "boolean",
                            "description": "true = hidden tab that closes afterwards; only when the user asks"}},
            ["code"],
        ),
        use_browser,
    ),
]
