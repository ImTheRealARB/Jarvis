"""
past.py: past_requests, so Jarvis can look up what you asked before and what it did.

A conversation is forgotten after a few quiet minutes, so "what did you change in
my settings?" got a guess for an answer (2027-01-01). data/history.jsonl had the
request all along; only the History page could read it.
"""

from datetime import datetime, timedelta

from jarvis import history
from jarvis.tools.schema import tool

_SHOWN = 4000  # characters given to the model: about 1,300 tokens
_MAX_STEPS = 15


def _entry(e: dict) -> str:
    lines = [f"{datetime.fromisoformat(e['at']):%a %d %b %H:%M} asked: {e['text'][:300]}"]
    steps = e.get("steps")
    if steps:
        lines += [f"  did {step}" for step in steps[:_MAX_STEPS]]
        if len(steps) > _MAX_STEPS:
            lines.append(f"  and {len(steps) - _MAX_STEPS} more steps")
    elif e.get("tools"):  # written before steps were kept
        lines.append(f"  used {', '.join(e['tools'])} (details were not kept then)")
    lines.append(f"  failed: {e['error']}" if e.get("error") else f"  answered: {e['reply'][:300]}")
    return "\n".join(lines)


def past_requests(words: str = "", days: float = 7) -> str:
    # Whole days: "yesterday" (1) at ten in the evening includes yesterday morning.
    since = (datetime.now() - timedelta(days=days)).date().isoformat()
    found = [e for e in history.recent(200, words) if e["at"] >= since]
    if not found:
        return f"Nothing in the last {days:g} days{f' with the words {words!r}' if words else ''}. Try fewer words or more days."
    shown, size = [], 0
    for e in found:  # the newest first
        entry = _entry(e)
        if shown and size + len(entry) > _SHOWN:
            shown.append(f"({len(found) - len(shown)} older ones not shown: search with words)")
            break
        shown.append(entry)
        size += len(entry)
    return "The newest first:\n" + "\n".join(shown)


TOOLS = [
    (
        tool(
            "past_requests",
            "Look up what the user asked you before and every step you took, newest first. For 'what did you do', 'what did I "
            "ask yesterday', 'do that again', 'undo what you changed'.",
            {
                "words": {"type": "string", "description": "Only requests or answers with all of these words. Leave out for the newest ones."},
                "days": {"type": "number", "description": "How many days back: 0 = today, 1 = since yesterday (default 7)"},
            },
        ),
        past_requests,
    ),
]
