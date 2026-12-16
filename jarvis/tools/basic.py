"""basic.py: tools that need no account. Also a good template to copy."""

import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from jarvis import config
from jarvis.tools.schema import tool

# Friendly city/abbreviation -> IANA timezone name so voice queries like
# "what time is it in London" work without forcing the model to guess IANA IDs.
_TIMEZONE_ALIASES = {
    "india": "Asia/Kolkata",
    "ist": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "london": "Europe/London",
    "uk": "Europe/London",
    "gmt": "UTC",
    "utc": "UTC",
    "new york": "America/New_York",
    "nyc": "America/New_York",
    "est": "America/New_York",
    "san francisco": "America/Los_Angeles",
    "sf": "America/Los_Angeles",
    "pst": "America/Los_Angeles",
    "tokyo": "Asia/Tokyo",
    "japan": "Asia/Tokyo",
    "singapore": "Asia/Singapore",
    "dubai": "Asia/Dubai",
    "sydney": "Australia/Sydney",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "frankfurt": "Europe/Frankfurt",
    "hong kong": "Asia/Hong_Kong",
}


def get_time(timezone: str = "") -> str:
    """Return current date and time for a requested city/timezone (or local default)."""
    raw = (timezone or "").strip()
    tz_name = _TIMEZONE_ALIASES.get(raw.lower(), raw) if raw else config.TIMEZONE
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return f"Unknown timezone or city '{timezone}'. Try an IANA name like 'Europe/London' or 'America/New_York'."
    now = datetime.now(tz)
    return now.strftime(f"%A %d %B %Y, %I:%M %p %Z ({tz_name})")


def copy_to_clipboard(text: str) -> str:
    """
    Put text on the Windows clipboard, ready to paste.

    Why: Jarvis can't draw with the mouse, so for "sketch this in Excalidraw"
    it writes the diagram as Mermaid text and copies it here; Excalidraw's own
    "Mermaid to Excalidraw" import turns that into a real drawing.
    clip.exe ships with Windows. UTF-16 (little-endian, no byte-order mark) keeps
    non-English characters intact; with a mark, clip.exe pastes it as an
    invisible first character that breaks the Mermaid import.
    """
    if not text.strip():
        return "Nothing to copy: the text was empty."
    subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True, timeout=5,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    return f"Copied {len(text)} characters to the clipboard."


TOOLS = [
    (
        tool(
            "get_time",
            "Get the current date and time in another city or timezone. Do NOT call for the user's local time (already in your prompt).",
            {"timezone": {"type": "string", "description": "City or IANA timezone, e.g. 'London', 'New York', 'Asia/Tokyo'"}},
        ),
        get_time,
    ),
    (
        tool(
            "copy_to_clipboard",
            "Put text on the clipboard so the user can paste it. For a diagram or sketch (\"draw how X works in "
            "Excalidraw\"), write a Mermaid flowchart (graph TD ...) and copy it: Excalidraw turns it into a drawing "
            "via More tools > Mermaid to Excalidraw.",
            {"text": {"type": "string", "description": "The exact text to copy"}},
            ["text"],
        ),
        copy_to_clipboard,
    ),
]
