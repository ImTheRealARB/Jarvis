"""
notes.py: "Jarvis, note that..." and "what did I note about...".

Notes live in data/notes.md, one line each with the date, protected by a
thread lock so concurrent reads/writes never collide.
"""

from datetime import datetime
import threading
from zoneinfo import ZoneInfo

from jarvis import config
from jarvis.tools.schema import tool

_FILE = config.DATA_DIR / "notes.md"
_lock = threading.Lock()


def add_note(text: str) -> str:
    clean = " ".join(text.split())  # keep one note per line
    stamp = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%Y-%m-%d %H:%M")
    with _lock:
        with _FILE.open("a", encoding="utf-8") as f:
            f.write(f"- [{stamp}] {clean}\n")
    return "Noted."


def read_notes(query: str = "", limit: int = 10) -> str:
    with _lock:
        if not _FILE.exists():
            return "No notes yet."
        content = _FILE.read_text(encoding="utf-8")
    lines = [l.strip("- \n") for l in content.splitlines() if l.strip()]
    if query:
        words = query.lower().split()
        lines = [l for l in lines if all(w in l.lower() for w in words)]
    if not lines:
        return f"No notes about '{query}'."
    return " | ".join(lines[-limit:])


TOOLS = [
    (tool("add_note", "Save a note for the user. 'Save this' with a document open is not a note: save that file (press_keys ctrl+s).", {"text": {"type": "string"}}, ["text"]), add_note),
    (
        tool(
            "read_notes",
            "Read the user's notes: the latest ones, or those matching a search.",
            {"query": {"type": "string", "description": "Words to search for; empty = latest notes"},
             "limit": {"type": "integer"}},
        ),
        read_notes,
    ),
]
