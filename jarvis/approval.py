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
import threading
from dataclasses import dataclass

from jarvis.tools.screen import front_window_title

# Tools that bring in text somebody else wrote -> what to call it in the question.
OUTSIDE_TEXT = {
    "web_search": "a web page",
    "read_webpage": "a web page",
    "use_browser": "a web page",
    "ask_my_accounts": "your email, calendar or files",
    # Mail, calendar invitations and pasted text are written by other people.
    "alfred_pending": "your mail or calendar",
    "alfred_calendar": "your calendar",
    "alfred_mail": "your mail",
    "alfred_notes": "your notes",
}
# Tools that can do damage with it.
GUARDED = frozenset({"click", "type_text", "press_keys", "use_browser", "claude_code_start"})

# A clear yes is made ONLY of these words ("yes", "ok go ahead", "yes please,
# send it"). "Yes but change the name" contains other words, so it is a new
# request, not a yes: the stored action would be the wrong one.
_YES = r"yes|yeah|yep|yup|sure|ok|okay|haan|go ahead|do it|do that|confirm|confirmed|approved|send it|click it|type it|run it|go for it"
_FILLER = r"please|jarvis|now|thanks|thank you|and|right|correct"  # "yes, right" was once taken for a no
_CLEAR_YES = re.compile(rf"(?=.*\b(?:{_YES})\b)(?:\b(?:{_YES}|{_FILLER})\b[\s,.!]*)+", re.I)
# "okay thanks" is how you wave something off, not how you approve it. So with
# a thank-you in it, "ok", "okay" and "sure" alone don't count: it needs a
# stronger word ("yes thanks", "go ahead, thanks").
_THANKS = re.compile(r"\bthank(?:s| you)\b", re.I)
_WEAK_YES = re.compile(r"\b(?:ok|okay|sure)\b", re.I)
_ANY_YES = re.compile(rf"\b(?:{_YES})\b", re.I)


@dataclass(frozen=True)
class Pending:
    """An action waiting for your yes."""
    question: str
    name: str  # the tool...
    arguments: str  # ...and its arguments, as the model sent them (JSON text)
    source: str | None  # the outside text read before it, or None (a risky click on its own)


# One open question per conversation: conversation id -> (the action, was it
# asked by voice). So a web request (server.py) can't throw away the question
# you are about to answer out loud, and a yes in chat.py can't approve it.
# Guarded by _waiting_lock because the on-screen display reads it from its own
# thread (see waiting()).
_waiting: dict[str, tuple[Pending, bool]] = {}
_waiting_lock = threading.Lock()
_requested: str | None = None  # a question a tool raised while it ran (see request)
_approved: str | None = None  # the question you said yes to, while its action runs


def is_yes(text: str) -> bool:
    text = text.strip()
    if _CLEAR_YES.fullmatch(text) is None:
        return False
    if _THANKS.search(text):  # needs a yes that is more than "ok"/"sure"
        return _ANY_YES.search(_WEAK_YES.sub("", text)) is not None
    return True


def _drop_old_voice(session_id: str) -> None:
    """
    There is one voice conversation at a time, and it gets a new id after a few
    quiet minutes: a question the old one left open can never be answered, so
    drop it. Call with _waiting_lock held.
    """
    for other, (_pending, voice) in list(_waiting.items()):
        if voice and other != session_id:
            del _waiting[other]


def begin(session_id: str, text: str, voice: bool = False) -> tuple[Pending | None, str | None]:
    """
    A new request starts. Returns (the stored action you just approved or None,
    the outside text to be careful about from the start or None).
    """
    global _requested
    _requested = None  # left over from a request that was stopped
    with _waiting_lock:
        if voice:
            _drop_old_voice(session_id)
        # A question can be answered once, by the very next message.
        entry = _waiting.pop(session_id, None)
    if entry is None:
        return None, None
    pending = entry[0]
    return (pending if is_yes(text) else None), pending.source


def wait_for(session_id: str, pending: Pending, voice: bool = False) -> None:
    with _waiting_lock:
        if voice:
            _drop_old_voice(session_id)
        _waiting[session_id] = (pending, voice)
    print(f"[approval] asked: {pending.question} ({pending.name} {pending.arguments})")  # in full, for the log


def drop(session_id: str) -> None:
    """That conversation was forgotten: its open question goes with it."""
    with _waiting_lock:
        _waiting.pop(session_id, None)


def waiting() -> str | None:
    """
    The question the voice session is waiting on a yes for, or None. For the
    on-screen display; safe to call from any thread. Includes another program's
    question (ask_owner), since that one is answered by voice too.
    """
    asking = _owner_question
    if asking is not None and not asking.answered.is_set():
        return asking.question
    with _waiting_lock:
        return next((pending.question for pending, voice in _waiting.values() if voice), None)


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
    return f"I've just read {source}, so I'm checking first. Shall I {describe(name, arguments)}?"


def describe(name: str, arguments: str) -> str:
    """What a guarded action would really do, in words ('click "Send"'), from its arguments."""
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
    return action


def _short(value, limit: int = 120) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "... (longer)"


def not_done(question: str) -> str:
    """The tool result the model sees for an action that waits for your yes."""
    return f"Not done yet. The user is being asked: {question} If they say yes, it runs by itself."


# --- asked for ANOTHER program (the MCP server, jarvis/mcp_server.py) -----------
# Another program on this laptop (Claude Code, say) asks Jarvis to click or
# type. That program may itself have read a booby-trapped web page, so it is
# treated like outside text: EVERY action it asks for needs your yes. The
# difference from the questions above: the program is waiting on the other end
# of a connection, so its thread blocks in ask_owner() until you answer, then
# runs the action itself if you said yes.
#
# Who can answer: only the voice loop (listener.py calls answer_owner), i.e.
# you at the laptop. Not chat.py, not the Alexa server, and certainly not the
# asking program, which only ever gets the result.
@dataclass
class _OwnerQuestion:
    question: str
    answered: threading.Event
    yes: bool = False


_owner_question: _OwnerQuestion | None = None  # the question being asked right now
_owner_lock = threading.Lock()  # one such question at a time: a second program waits its turn
_announce = None  # set by main.py: says the question out loud and opens the microphone


def set_announcer(announce) -> None:
    """main.py hands over how to ask out loud (it needs the listener, which this file can't import)."""
    global _announce
    _announce = announce


def ask_owner(question: str, timeout: float) -> bool:
    """
    Ask YOU, out loud, and wait for the answer (blocks the calling thread).
    True only for a clear yes (is_yes) within `timeout` seconds; any other
    reply, or silence, is a no.
    """
    global _owner_question
    if _announce is None:
        # No voice loop (python main.py --no-voice): nobody could answer, so
        # say so instead of waiting the full timeout for nothing.
        raise RuntimeError("Jarvis can't ask the owner: the voice loop is off.")
    with _owner_lock:
        asking = _OwnerQuestion(question, threading.Event())
        _owner_question = asking
        print(f"[approval] asked for another program: {question}")
        try:
            _announce(question)  # may raise (e.g. Jarvis stayed busy): the caller reports it
            asking.answered.wait(timeout)
        finally:
            _owner_question = None
        print(f"[approval] answer for another program: {'yes' if asking.yes else 'no'}")
        return asking.yes


def answer_owner(text: str) -> str | None:
    """
    The voice loop heard you. If a program's question is open, this message
    answers it: returns the short reply to say for a yes ("Okay.") or None,
    in which case the message is handled as a normal request (and the
    question counts as a no, exactly like begin() does for Jarvis's own).
    """
    asking = _owner_question
    if asking is None or asking.answered.is_set():
        return None
    asking.yes = is_yes(text)
    # Only the newest question can be answered (see _waiting): a question
    # Jarvis itself left open before this one is gone too.
    with _waiting_lock:
        _waiting.clear()
    asking.answered.set()
    return "Okay." if asking.yes else None
