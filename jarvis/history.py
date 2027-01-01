"""
history.py: what you asked Jarvis and what it answered, kept on this laptop.

Until now a conversation was gone after a restart, and the only record was the
log, which is for finding faults and not for people. Four things read this:
  * the Jarvis window (settings/window.html): the History page
  * the command bar (suggest.py): "what did I ask last week?" while you type
  * Jarvis itself (tools/past.py): "what did you change in my settings yesterday?"
  * you: data/history.jsonl is plain text, one JSON object per line

Nothing here leaves the laptop. Typed text that a tool wrote into another app
is not in here, only your request, Jarvis's reply and the steps it took. JARVIS_HISTORY=false
stops new lines; "Clear history" in the window deletes the file.

Why one line per request (JSONL) and not one big JSON file: adding a line
never rewrites the lines before it, so a crash can damage at most the newest.

Must not import jarvis.config: the window uses this file, and it has to open
even when the settings are broken (the same rule as settings/schema.py).
"""

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data" / "history.jsonl"
MAX_LINES = 5000   # about a year of heavy use, ~1.5 MB
_TRIM_AT = 5500    # trimmed in steps, so the file isn't rewritten on every request

_lock = threading.Lock()


def _read(path: Path) -> list[dict]:
    """Every readable line, oldest first. A damaged line (a crash mid-write) is skipped and said so."""
    if not path.exists():
        return []
    entries, damaged = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                entry["text"], entry["reply"], entry["at"]  # the fields every reader relies on
            except (ValueError, KeyError, TypeError):
                damaged += 1
                continue
            entries.append(entry)
    if damaged:
        print(f"[history] skipped {damaged} unreadable line(s) in {path.name}")
    return entries


def add(text: str, reply: str, *, path: str = "model", ms: int = 0, trigger: str = "",
        tools: list[str] | None = None, error: str | None = None, steps: list[str] | None = None) -> dict:
    """
    Remember one request.
      path     how it was answered: "instant", "learned", "routine", "approved" or "model"
      ms       from the end of your request to the end of the answer
      trigger  how you asked: "key", "typed", "click", "wake", "follow-up", "remote"
      steps    what each tool did, one short line each (brain._step)
    """
    entry = {"id": uuid.uuid4().hex[:12], "at": datetime.now().isoformat(timespec="seconds"), "text": text,
             "reply": reply, "path": path, "ms": int(ms), "trigger": trigger, "tools": tools or [], "error": error, "steps": steps or []}
    with _lock:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if FILE.stat().st_size > _TRIM_AT * 120:  # cheap test first: a line is rarely under 120 bytes
            entries = _read(FILE)
            if len(entries) > _TRIM_AT:
                _write(entries[-MAX_LINES:])
    return entry


def _write(entries: list[dict]) -> None:
    """Replace the whole file in one step (os.replace), so a crash leaves either the old one or the new one."""
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
    os.replace(tmp, FILE)


def recent(limit: int = 200, query: str = "") -> list[dict]:
    """The newest requests first. query: only those with every one of its words in the request or the reply."""
    words = query.lower().split()
    with _lock:
        entries = _read(FILE)
    found = (e for e in reversed(entries) if all(w in f"{e['text']} {e['reply']}".lower() for w in words))
    return [e for e, _ in zip(found, range(limit))]


def remove(entry_id: str) -> None:
    with _lock:
        _write([e for e in _read(FILE) if e.get("id") != entry_id])


def clear() -> None:
    """Forget everything."""
    with _lock:
        FILE.unlink(missing_ok=True)
