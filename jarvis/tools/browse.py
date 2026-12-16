"""
browse.py: web search and browser use through OpenCode Browse, which drives
Ankith's REAL browser (his tabs, extensions and logins).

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
from pathlib import Path


from jarvis.tools.schema import tool

_BROWSE_EXE = Path.home() / ".local" / "bin" / "browse.exe"
if not _BROWSE_EXE.exists():
    raise SystemExit(f"JARVIS_ALLOW_DESKTOP is on but OpenCode Browse is not installed ({_BROWSE_EXE}).")

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True, name="browse-mcp").start()
_requests: asyncio.Queue | None = None
_server_task: asyncio.Task | None = None
_connect_lock: asyncio.Lock | None = None
_JS_ERR_PREFIX = "__BROWSE_JS_ERROR__:"


async def _serve(ready: asyncio.Future) -> None:
    """Open the MCP connection, then process queued scripts until it breaks."""
    global _requests
    _requests = asyncio.Queue()
    # Imported here, not at the top: the MCP library costs about 0.3 s to
    # import, and Browse now connects only after Jarvis is ready, so this
    # keeps that cost off startup.
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=str(_BROWSE_EXE), args=["mcp"])
    log_path = Path(__file__).resolve().parents[2] / "data" / "browse.log"
    with open(log_path, "a", encoding="utf-8") as errlog:
        try:
            async with stdio_client(params, errlog=errlog) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                ready.set_result(True)
                while True:
                    code, timeout_ms, reply = await _requests.get()
                    try:
                        reply.set_result(await session.call_tool("execute", {"code": code, "timeoutMs": timeout_ms}))
                    except Exception as e:
                        reply.set_exception(e)
                        if _requests.empty():
                            raise  # transport likely died; exit so _ensure_connected reconnects
        except Exception as e:
            if not ready.done():
                ready.set_exception(e)
            raise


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


def _run_once(code: str, timeout_s: float) -> str:
    reply: concurrent.futures.Future = concurrent.futures.Future()
    _loop.call_soon_threadsafe(_requests.put_nowait, (code, int(timeout_s * 1000), reply))
    result = reply.result(timeout=timeout_s + 15)
    text = "\n".join(getattr(part, "text", "") for part in result.content)
    if result.isError:
        raise RuntimeError(f"Browse: {text[:600]}")
    if _JS_ERR_PREFIX in text:
        msg = text.split(_JS_ERR_PREFIX, 1)[1].strip()
        raise RuntimeError(f"Browse script error: {msg[:800]}")
    return text[:6000]


def _execute(code: str, timeout_s: float = 45) -> str:
    """
    Run one Browse script. Only CONNECTING is retried, never the script.

    Once a script has been sent we cannot tell whether it ran: a timeout or
    a dropped connection can happen after it already clicked or typed
    something. Running it again could click "Send" twice, so a failure
    after sending is reported to the model instead of retried.
    """
    try:
        _connect()
    except Exception as first_err:  # nothing was sent yet: safe to retry
        print(f"[browse] connection hiccup ({first_err}), reconnecting once...")
        asyncio.run_coroutine_threadsafe(_reset_connection(), _loop).result(timeout=10)
        _connect()
    try:
        return _run_once(code, timeout_s)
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


def use_browser(code: str) -> str:
    # Wrap script so JS exceptions return a visible error instead of empty output,
    # and the background tab always closes cleanly in finally.
    wrapped = (
        "try {\n"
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
        "} finally {\n"
        "  await page.close().catch(() => {});\n"
        "}"
    )
    return _execute(wrapped, timeout_s=60)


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
            "shopping sites...), in a background tab. `code` is JavaScript run with a Playwright-style `page`: "
            "start with `await page.goto(url)`, read with `await page.evaluate(() => document.body.innerText.slice(0, 4000))`, "
            "act with `await page.getByRole('button', {name: 'Search'}).click()` or `await page.getByLabel('Email').fill('x')`, "
            "and `return` what you need. No require/fetch/fs. The tab closes afterwards. "
            "The script itself runs OUTSIDE the page: `document` and `window` exist only inside a "
            "`page.evaluate(() => ...)` callback, and values passed into it must be plain JSON (no functions). "
            "Never send, post, delete, buy or submit without the user's yes. "
            "To just show him a page, use open_website instead.",
            {"code": {"type": "string", "description": "The script body (it runs inside an async function)"}},
            ["code"],
        ),
        use_browser,
    ),
]
