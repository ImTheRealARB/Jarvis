"""
web.py: read_webpage(url) downloads one page and returns its readable text,
so the model can answer from the page itself (~0.5 s, plain HTTP, no browser).

Searching is in browse.py (Google in Ankith's own browser via OpenCode Browse).
"""

import re
import threading

import requests

from jarvis.tools.schema import tool

# The HTML parser (BeautifulSoup and its helpers, ~200 ms) is imported in
# read_webpage, not at startup; main.py preloads it right after "ready".
PRELOAD = ("bs4",)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
    )
}
# Per-thread Session so parallel read_webpage calls never share one unsynchronized Session.
_tls = threading.local()
_MAX_CHARS = 6000
_MAX_BYTES = 512 * 1024  # 512 KB download cap prevents huge pages from stalling RAM/CPU


def _session() -> requests.Session:
    sess = getattr(_tls, "session", None)
    if sess is None:
        sess = requests.Session()
        _tls.session = sess
    return sess


def read_webpage(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    with _session().get(url, headers=_HEADERS, timeout=15, stream=True) as response:
        response.raise_for_status()
        ctype = response.headers.get("Content-Type", "").lower()
        if ctype and not any(t in ctype for t in ("text/", "html", "xml", "json", "xhtml")):
            return f"Cannot read {url}: content type is '{ctype}' (not readable web text)."

        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= _MAX_BYTES:
                break
        encoding = response.encoding or "utf-8"
        raw_html = b"".join(chunks).decode(encoding, errors="replace")

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw_html, "lxml")
    for junk in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        junk.decompose()
    title = soup.title.get_text(strip=True) if soup.title else url

    # Prefer the main article/body container when substantial, avoiding sidebar noise.
    body = ""
    for selector in ("article", "main"):
        node = soup.find(selector)
        if node is not None:
            candidate = re.sub(r"\s*\n\s*", "\n", node.get_text("\n"))
            candidate = re.sub(r"[ \t]+", " ", candidate).strip()
            if len(candidate) >= 300:
                body = candidate
                break
    if not body:
        body = re.sub(r"\s*\n\s*", "\n", soup.get_text("\n"))
        body = re.sub(r"[ \t]+", " ", body).strip()

    if len(body) > _MAX_CHARS:
        body = body[:_MAX_CHARS] + " ...[page cut here]"
    return f"{title}\n{body}"


_READ = (
    tool(
        "read_webpage",
        "Read the text of one web page (a link from web_search, or one the user gives you).",
        {"url": {"type": "string"}},
        ["url"],
    ),
    read_webpage,
)

TOOLS = [_READ]
