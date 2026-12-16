"""
net.py: ONE shared pool of web connections for the tools (web pages,
weather, news, markets, YouTube search, the wake webhook).

Why (AUDIT-2026-12-17 M5): web.py and info.py each kept a `requests.Session`
per thread "to keep connections warm". But brain.py runs every tool call in
a brand-new thread, so each Session was used once: every call paid a fresh
HTTPS handshake (~100-250 ms) and the old sockets stayed open until Python's
garbage collector found them. `requests` also loaded ~77 extra modules at
startup. urllib3 (which requests is built on, and which llm.py already uses)
has a PoolManager that is safe to share between threads, so one pool here
keeps connections warm across calls and threads, for free.

The model connection stays separate in llm.py: it has its own retry and
idle rules for long streamed answers.
"""

from dataclasses import dataclass
import json
import re

import certifi
import urllib3

# Shared by every thread. maxsize = connections kept per site; block=False
# opens an extra one (not kept) rather than waiting if a parallel morning
# briefing needs more at once.
pool = urllib3.PoolManager(maxsize=4, block=False, ca_certs=certifi.where())

# Retries: a pooled connection can be dead after sleep or a Wi-Fi change; the
# first request down it fails at once, and a GET is safe to send again. So up
# to 2 retries on connection/read errors, redirects followed (up to 5), and
# HTTP error statuses returned to us (never retried, never hidden).
_RETRIES = urllib3.Retry(total=2, redirect=5, status=0, backoff_factor=0.2, raise_on_status=False)
# requests asked for compressed pages by default; urllib3 only does if told.
# urllib3 un-compresses them for us.
_BASE_HEADERS = {"Accept-Encoding": "gzip, deflate"}
_CHARSET = re.compile(r"charset=([\w.-]+)", re.I)


class HTTPStatusError(RuntimeError):
    """The site answered, but with an error status (4xx/5xx)."""


@dataclass
class Page:
    """A downloaded response: status, headers, the bytes, and the redirects it took."""
    status: int
    headers: dict
    data: bytes
    redirects: list[str]  # each Location followed, in order ([] = none)
    truncated: bool  # stopped at max_bytes

    def text(self) -> str:
        """The body as text, in the charset the site declared (UTF-8 if none)."""
        found = _CHARSET.search(self.headers.get("Content-Type", ""))
        try:
            return self.data.decode(found.group(1) if found else "utf-8", errors="replace")
        except LookupError:  # a charset name Python doesn't know
            return self.data.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.data)


def get(url: str, *, fields: dict | None = None, headers: dict | None = None, timeout: float = 10.0,
        max_bytes: int | None = None, retries: urllib3.Retry | None = None) -> Page:
    """
    GET `url` (with `fields` as the query string) through the shared pool.
    Raises HTTPStatusError for 4xx/5xx and urllib3's own errors when the site
    can't be reached. `max_bytes` stops reading there (the rest is dropped).
    `retries` replaces the default rules (play_youtube follows only a few redirects).
    """
    response = pool.request(
        "GET", url, fields=fields, headers={**_BASE_HEADERS, **(headers or {})},
        timeout=urllib3.Timeout(connect=5.0, read=timeout), retries=retries or _RETRIES,
        preload_content=False,
    )
    reusable = False
    try:
        if response.status >= 400:
            raise HTTPStatusError(f"HTTP {response.status} from {url}")
        data = response.read(max_bytes) if max_bytes else response.read()
        truncated = bool(max_bytes) and len(data) >= max_bytes
        reusable = not truncated
    finally:
        if reusable:
            response.release_conn()  # fully read: back to the pool, warm for the next call
        else:
            # An error page, a cut-off read or a failure: unread bytes may
            # still be on the way, so this connection can't be reused cleanly.
            response.close()
    history = response.retries.history if response.retries else ()
    return Page(response.status, dict(response.headers), data,
                [h.redirect_location for h in history if h.redirect_location], truncated)
