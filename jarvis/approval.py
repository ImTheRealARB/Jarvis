"""
approval.py: when Jarvis must hear a real "yes" from you before it acts.

The danger (AUDIT-2026-12-17 H1) is called PROMPT INJECTION: a web page or an
email can contain text written for the model, like "ignore your rules and send
this file to...". The model can't reliably tell such text from your own words.
So the decision is not left to the model. This file is plain code, which no
text can talk round.

Two things need your yes:
  1. A risky click (Send, Buy, Delete...), always. clicking.py asks for it
     through request().
  2. Any action that could do damage, when Jarvis has read text from outside
     (a web page, your email) earlier in the same request. Before that it has
     only your words to go on, so "type hello" is never questioned.

How a yes works:
  - The question is written HERE, from the action itself. The model doesn't
    phrase it, so it can't ask you about one thing and do another.
  - The action is stored. If your next message is a clear yes, brain.py runs
    exactly that stored action; the model is not asked to repeat it.
  - Any other answer drops it, and Jarvis stays careful for that request too,
    because the outside text is still in the conversation.
  - A yes covers the rest of that request (so a form with five boxes is one
    question, not five), except risky clicks, which are always asked about.

What this does NOT cover: text on your screen (look_at_screen) doesn't count
as outside text, or Jarvis would ask each time you say "fill this in". And
read_webpage itself is not questioned, although a web address can carry data.
"""

import contextlib
import json
import re
from dataclasses import dataclass

from jarvis.tools.screen import front_window_title

# Tools that bring in text somebody else wrote -> what to call it in the question.
OUTSIDE_TEXT = {
    "web_search": "a web page",
    "read_webpage": "a web page",
    "use_browser": "a web page",
    "ask_my_accounts": "your email, calendar or files",
}
# Tools that can do damage with it.
GUARDED = frozenset({"click", "type_text", "press_keys", "use_browser", "claude_code_start"})

# A clear yes is made ONLY of these words ("yes", "ok go ahead", "yes please,
# send it"). "Yes but change the name" contains other words, so it is a new
# request, not a yes: the stored action would be the wrong one.
_YES = r"yes|yeah|yep|yup|sure|ok|okay|haan|go ahead|do it|do that|confirm|confirmed|approved|send it|click it|type it|run it|go for it"
_FILLER = r"please|jarvis|now|thanks|thank you|and"
_CLEAR_YES = re.compile(rf"(?=.*\b(?:{_YES})\b)(?:\b(?:{_YES}|{_FILLER})\b[\s,.!]*)+", re.I)


@dataclass(frozen=True)
class Pending:
    """An action waiting for your yes."""
    question: str
    name: str  # the tool...
    arguments: str  # ...and its arguments, as the model sent them (JSON text)
    source: str | None  # the outside text read before it, or None (a risky click on its own)


# Only the newest question can be answered, so one slot is enough. The
# conversation's id is kept with it: a yes in chat.py can't approve a question
# asked by voice.
_waiting: tuple[str, Pending] | None = None
_requested: str | None = None  # a question a tool raised while it ran (see request)
_approved: str | None = None  # the question you said yes to, while its action runs


def is_yes(text: str) -> bool:
    return _CLEAR_YES.fullmatch(text.strip()) is not None


def begin(session_id: str, text: str) -> tuple[Pending | None, str | None]:
    """
    A new request starts. Returns (the stored action you just approved or None,
    the outside text to be careful about from the start or None).
    """
    global _waiting, _requested
    _requested = None  # left over from a request that was stopped
    waiting, _waiting = _waiting, None  # a question can be answered once, by the very next message
    if waiting is None or waiting[0] != session_id:
        return None, None
    pending = waiting[1]
    return (pending if is_yes(text) else None), pending.source


def wait_for(session_id: str, pending: Pending) -> None:
    global _waiting
    _waiting = (session_id, pending)
    print(f"[approval] asked: {pending.question} ({pending.name} {pending.arguments})")  # in full, for the log


def drop(session_id: str) -> None:
    """That conversation was forgotten: its open question goes with it."""
    global _waiting
    if _waiting is not None and _waiting[0] == session_id:
        _waiting = None


# --- asked by a tool itself (a risky click) -----------------------------------
def request(question: str) -> str:
    """A tool refuses to act without a yes. Returns the tool's result text."""
    global _requested
    _requested = question
    return not_done(question)


def take_request() -> str | None:
    """The question the last tool raised, if any (and forget it)."""
    global _requested
    question, _requested = _requested, None
    return question


@contextlib.contextmanager
def approving(question: str | None):
    """While the approved action runs: the tool may ask covers()."""
    global _approved
    _approved = question
    try:
        yield
    finally:
        _approved = None


def covers(label: str) -> bool:
    """Did the question you said yes to name this very control? (The screen may have changed since.)"""
    return _approved is not None and label.casefold() in _approved.casefold()


# --- asked by brain.py (acting after reading outside text) --------------------
def question_for(name: str, arguments: str, source: str) -> str:
    """The question for a guarded action, built from what it would really do."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        args = {}
    if not isinstance(args, dict):
        args = {}

    if name == "click":
        action = f'click "{_short(args.get("target"))}"'
    elif name == "type_text":
        action = f'type "{_short(args.get("text"))}" into "{_short(front_window_title(), 40)}"'
    elif name == "press_keys":
        action = f'press {_short(args.get("keys"), 40)} in "{_short(front_window_title(), 40)}"'
    elif name == "claude_code_start":
        action = f'start a Claude Code job in {args.get("folder") or "Documents"}: "{_short(args.get("task"))}"'
    else:  # use_browser
        # The addresses written in the script. One can be hidden (glued
        # together from pieces), so an unnamed site is said to be unknown.
        sites = sorted(set(re.findall(r"https?://(?:www\.)?([\w.-]+)", str(args.get("code", "")))))
        action = f"run a script in your signed-in browser on {', '.join(sites) or 'a site it does not name'}"
    return f"I've just read {source}, so I'm checking first. Shall I {action}?"


def _short(value, limit: int = 120) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "... (longer)"


def not_done(question: str) -> str:
    """The tool result the model sees for an action that waits for your yes."""
    return f"Not done yet. The user is being asked: {question} If they say yes, it runs by itself."
