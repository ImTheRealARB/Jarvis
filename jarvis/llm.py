"""
llm.py: the one connection Jarvis uses to talk to its models on OpenCode Go.

OpenCode Go speaks the OpenAI "chat completions" format: you POST a JSON
request and get JSON back, or a stream of small JSON pieces (Server-Sent
Events, "SSE": lines that start with "data: ").

Why this file talks HTTP itself instead of using the official openai library:
the library loads about 1,070 Python files at startup (its own 781 plus
pydantic, httpx, trio, rich and others), which was the biggest part of
Jarvis's start: 2 s on a warm disk and far more after a reboot, when
every file is read from disk and virus-scanned. Jarvis uses exactly one
thing from it: "send a request, read the answer". urllib3 does that, and it
is already loaded (requests uses it), so this costs no extra files.

What it keeps from the library, on purpose:
- ONE shared pool of warm HTTPS connections (brain, screen reading and the
  control picker all reuse it), thread-safe.
- Explicit timeouts: 5 s to connect, 45 s between bytes of an answer.
- Two retries on the same errors the library retried (connection errors,
  timeouts, HTTP 408/409/429/5xx), with a log line for each, so a slow
  answer caused by a retry is never mistaken for a slow model.
"""

import json
import random
import threading
import time
from urllib.parse import urlsplit

import urllib3

from jarvis import config, net

_URL = config.OPENCODE_GO_BASE_URL.rstrip("/") + "/chat/completions"
_TIMEOUT = urllib3.Timeout(connect=5.0, read=45.0)
_MAX_RETRIES = 2
_RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}
# A pooled connection unused for this long is dropped before the next
# request. After a sleep or a Wi-Fi change an old socket can be dead
# without anyone being told, and a request sent down it would hang until the
# 45 s read timeout. A new connection costs only ~25-160 ms (measured), now
# that the certificate list is read once (net.tls_context).
_IDLE_DROP_SECONDS = 60.0

# certifi's certificate list, the same one the openai library used, so the
# same servers are trusted as before. net.PoolManager reads that list once for
# the whole program instead of once per connection (see net.py).
_pool = net.PoolManager(maxsize=5, block=False)
_last_used = 0.0
_pool_lock = threading.Lock()


class ModelError(RuntimeError):
    """
    The model server refused or failed the request (after any retries).
    status: the HTTP code it answered with, or None if there was no answer at
    all. voice/trouble.py uses it to tell you what is actually wrong.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _headers(session: str) -> dict:
    return {
        "Authorization": f"Bearer {config.OPENCODE_GO_API_KEY}",
        "Content-Type": "application/json",
        # OpenCode Go REJECTS requests without this header ("MissingSessionID").
        # Same id per conversation = cheaper prompt caching.
        "x-opencode-session": session,
    }


def _error_text(raw: bytes) -> str:
    """The server's own error message, from either JSON error shape it uses."""
    try:
        data = json.loads(raw)
        error = data.get("error") or {}
        return error.get("message") or json.dumps(data)[:300]
    except (ValueError, AttributeError):
        return raw[:300].decode("utf-8", "replace")


def _retry_wait(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before retry number `attempt` (0-based)."""
    try:
        asked = float(retry_after) if retry_after else None
    except ValueError:
        asked = None  # an HTTP date instead of seconds: use our own backoff
    if asked is not None and 0 < asked <= 10:
        return asked
    return 0.5 * 2 ** attempt * random.uniform(0.75, 1.0)  # 0.4-0.5 s, then 0.75-1 s


def _post(session: str, body: dict, stream: bool,
          cancelled: threading.Event | None = None) -> urllib3.BaseHTTPResponse:
    """
    POST one request, retrying as described at the top. Returns a 200 response.

    cancelled: set by the caller when nobody wants the answer any more (you
    pressed Stop). A request already sent can't be taken back, but no retry
    follows it: before, up to two more went out after Stop, each using some
    of the OpenCode allowance (AUDIT-2026-12-17 M4).
    """
    global _last_used
    with _pool_lock:
        if time.monotonic() - _last_used > _IDLE_DROP_SECONDS:
            _pool.clear()  # see _IDLE_DROP_SECONDS
        _last_used = time.monotonic()
    payload = json.dumps(body).encode()
    path = urlsplit(_URL).path
    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = _pool.request(
                "POST", _URL, body=payload, headers=_headers(session),
                timeout=_TIMEOUT, retries=False, preload_content=not stream,
            )
        except urllib3.exceptions.HTTPError as error:  # no connection, timeout, dropped socket
            if attempt == _MAX_RETRIES:
                raise ModelError(f"could not reach the model server: {error}") from error
            wait = _retry_wait(attempt, None)
            print(f"[llm] {type(error).__name__} on {path}; retry {attempt + 1} of {_MAX_RETRIES} in {wait:.1f}s")
        else:
            if response.status == 200:
                return response
            raw = response.data  # the (short) error body; reading it frees the connection
            message = f"HTTP {response.status} from the model server: {_error_text(raw)}"
            if response.status not in _RETRY_STATUSES or attempt == _MAX_RETRIES:
                print(f"[llm] {message}")
                raise ModelError(message, response.status)
            wait = _retry_wait(attempt, response.headers.get("retry-after"))
            print(f"[llm] HTTP {response.status} from {path}; retry {attempt + 1} of {_MAX_RETRIES} in {wait:.1f}s")
        if cancelled is None:
            time.sleep(wait)
        elif cancelled.wait(wait):  # sleeps like the line above, but wakes at once when it is set
            print("[llm] stopped: no retry")
            raise ModelError("stopped by the user before the retry")
    raise AssertionError("unreachable")


def complete(session: str, **body) -> str:
    """
    One request, answered in one piece. Returns the reply's text ("" if the
    model sent none). `body` is the chat-completions request: model,
    messages, max_tokens, reasoning_effort, and so on.
    """
    response = _post(session, body, stream=False)
    data = json.loads(response.data)
    if "error" in data:
        raise ModelError(f"model server error: {_error_text(response.data)}", response.status)
    return data["choices"][0]["message"].get("content") or ""


class Stream:
    """
    A streamed reply. Iterate it to get each piece as a dict (the "chunk"
    JSON the server sends, e.g. chunk["choices"][0]["delta"]["content"]).
    close() hangs up at once, mid-reply too (that is how Stop works).
    """

    def __init__(self, response: urllib3.BaseHTTPResponse):
        self._response = response

    def __iter__(self):
        pending = b""
        while True:
            # read1: whatever has arrived (up to 64 KB), without waiting to
            # fill the buffer, so each word is handed on as soon as it lands.
            data = self._response.read1(65536)
            if not data:
                return
            pending += data
            *lines, pending = pending.split(b"\n")
            for line in lines:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue  # blank separators, ": keep-alive" comments, "event:" lines
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    self._response.drain_conn()  # read the rest so the connection is reused
                    return
                chunk = json.loads(payload)
                if "error" in chunk:  # an error that arrives after the stream began
                    raise ModelError(f"model server error mid-reply: {_error_text(payload)}", 200)
                yield chunk

    def close(self) -> None:
        self._response.close()


def stream(session: str, cancelled: threading.Event | None = None, **body) -> Stream:
    """Send the request and return once the server starts answering (see Stream; `cancelled`: see _post)."""
    return Stream(_post(session, dict(body, stream=True), stream=True, cancelled=cancelled))


def preconnect() -> None:
    """
    Open (or refresh) a warm connection in the background, so the next
    request skips the network handshake. Called when you press the talk key:
    you speak for a second or more, which hides the handshake completely.
    A tiny GET of the model list costs no allowance.
    """

    def run() -> None:
        global _last_used
        with _pool_lock:
            if time.monotonic() - _last_used <= _IDLE_DROP_SECONDS:
                return  # a recent request left a warm connection already
            _pool.clear()
            _last_used = time.monotonic()
        try:
            url = config.OPENCODE_GO_BASE_URL.rstrip("/") + "/models"
            _pool.request("GET", url, headers=_headers("preconnect"), timeout=_TIMEOUT, retries=False)
        except urllib3.exceptions.HTTPError as error:
            print(f"[llm] preconnect failed (the request will connect itself): {error}")

    threading.Thread(target=run, daemon=True, name="llm-preconnect").start()


def json_with(reply: str, key: str) -> dict | None:
    """
    The first JSON object in a model's reply that has `key`, or None.

    Models sometimes chat around their JSON ("The {File} menu is open.
    {"x": 12, "y": 34}"). The old pattern, "from the first { to the last }",
    swallowed the chat too and then failed to parse. Here each { is tried in
    turn: raw_decode reads one complete JSON value from that spot and ignores
    whatever follows it.
    """
    reply = reply or ""
    start = reply.find("{")
    while start != -1:
        try:
            found, _ = _JSON.raw_decode(reply, start)
            if key in found:
                return found
        except json.JSONDecodeError:
            pass  # this { was not the start of JSON; try the next one
        start = reply.find("{", start + 1)
    return None


_JSON = json.JSONDecoder()
