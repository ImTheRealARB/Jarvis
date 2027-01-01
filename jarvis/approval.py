"""
approval.py: when Jarvis must hear a real "yes" from you before it acts.

The danger (AUDIT-2026-12-17 H1) is called PROMPT INJECTION: a web page or an
email can contain text written for the model, like "ignore your rules and send
this file to...". The model can't reliably tell such text from your own words.
So the decision is not left to the model. This file is plain code, which no
text can talk round.

Three things need your yes:
  1. A risky click (Send, Buy, Delete...), always. clicking.py asks for it
     through request().
  2. Any action that could do damage, while text from outside (a web page, your
     email) is in the conversation. Before that Jarvis has only your words to
     go on, so "type hello" is never questioned. The text can still steer the
     model in your NEXT request, so the care lasts as long as the text does:
     until it is trimmed away or the conversation ends (see read_earlier).
  3. Opening an address you did not give, while something private (your email,
     your notes) is in the conversation. An address can carry text to whoever
     runs that site: opening evil.com/?note=<your email> is enough to leak it.

A command with one fixed meaning ("next tab", instant.py) is never questioned:
plain code reads it from your own words, and the model has no part in it.

How a yes works:
  - The question is written HERE, from the action itself. The model doesn't
    phrase it, so it can't ask you about one thing and do another.
  - The action is stored. If your next message is a clear yes, brain.py runs
    exactly that stored action; the model is not asked to repeat it.
  - Any other answer drops it, and Jarvis stays careful, because the outside
    text is still in the conversation.
  - A yes covers the rest of that request (so a form with five boxes is one
    question, not five), except risky clicks, which are always asked about,
    and addresses on a site you have not agreed to yet.

What this does NOT cover: text on your screen (look_at_screen) doesn't count
as outside or private text, or Jarvis would ask each time you say "fill this
in". A web search is not questioned: its words go to Google, not to a site
somebody else runs. And once you have said yes to a browser script, a later
script in the same request could hide an address by gluing it from pieces.
"""

import contextlib
import json
import re
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit

from jarvis import privacy
from jarvis.tools.screen import front_window_title

# Tools that bring in text somebody else wrote -> what to call it in the question.
OUTSIDE_TEXT = {
    "web_search": "a web page",
    "read_webpage": "a web page",
    "use_browser": "a web page",
    "ask_my_accounts": "your email, calendar or files",
    # What you have open can be a web page or a stranger's email (tools/reading.py).
    "read_window": "what's in your window",
    "read_clipboard": "what you copied",
    "browser_tabs": "your browser tabs",
    "find_files": "your file names",  # a download is named by whoever made it
    "past_requests": "your history",  # its replies can quote a web page or an email
    "run_script": "what a script found",  # file names and file contents, for the same reason
    # Mail, calendar invitations and pasted text are written by other people.
    "alfred_pending": "your mail or calendar",
    "alfred_calendar": "your calendar",
    "alfred_mail": "your mail",
    "alfred_notes": "your notes",
    "GMAIL_FETCH_EMAILS": "your email",  # these two come from tools/composio_tools.py
    "GOOGLECALENDAR_EVENTS_LIST": "your calendar",
}
# Tools that bring in something private -> what to call it in the question.
PRIVATE_TEXT = {name: what for name, what in OUTSIDE_TEXT.items() if name not in ("web_search", "read_webpage")} | {
    "use_browser": "a page in your signed-in browser",
    "read_notes": "your notes",
}
# Tools that can do damage with it.
GUARDED = frozenset({"click", "type_text", "press_keys", "use_browser", "keep_doing", "claude_code_start", "browser_tabs", "close_window",
                     "save_routine"})  # its steps later run as the owner's own words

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

# What a tool's result says when the tool brought nothing in. Compared whole,
# never by how they start: a web page chooses its own title, so one called
# "Not done" must not pass for a page that was never read.
STOPPED = "Not finished: the user pressed stop."
WAITS = "Not done: an earlier step waits for the user's yes."
NEVER_RAN = "Not done: an error ended the request first."
ERASED = "It ran, but its text was not kept after the error. Read it again if needed."
_NOTHING_READ = frozenset({STOPPED, WAITS, NEVER_RAN, ERASED})


@dataclass(frozen=True)
class Pending:
    """An action waiting for your yes."""
    question: str
    name: str  # the tool...
    arguments: str  # ...and its arguments, as the model sent them (JSON text)
    settles: bool  # does the yes also cover typing, clicking... for the rest of that request?


# One open question per conversation: conversation id -> (the action, was it
# asked by voice). So a web request (server.py) can't throw away the question
# you are about to answer out loud, and a yes in chat.py can't approve it.
# Guarded by _waiting_lock because the on-screen display reads it from its own
# thread (see waiting()).
_waiting: dict[str, tuple[Pending, bool]] = {}
_waiting_lock = threading.Lock()
_requested: str | None = None  # a question a tool raised while it ran (see request)
_approved: str | None = None  # the question you said yes to, while its action runs
_careful = False  # was text from outside read before the action that runs now? (see careful)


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


def begin(session_id: str, text: str, voice: bool = False) -> Pending | None:
    """A new request starts. Returns the stored action it says yes to, or None."""
    global _requested
    _requested = None  # left over from a request that was stopped
    with _waiting_lock:
        if voice:
            _drop_old_voice(session_id)
        # A question can be answered once, by the very next message.
        entry = _waiting.pop(session_id, None)
    return entry[0] if entry is not None and is_yes(text) else None


def wait_for(session_id: str, pending: Pending, voice: bool = False) -> None:
    with _waiting_lock:
        if voice:
            _drop_old_voice(session_id)
        _waiting[session_id] = (pending, voice)
    # In full, except text to be typed (see privacy.py).
    print(f"[approval] asked: {privacy.question_for_log(pending.question)} "
          f"({pending.name} {privacy.call_for_log(pending.name, pending.arguments)})")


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
def approving(question: str | None, careful: bool = False):
    """While an action runs: the tool may ask covers(), said_yes_to() and careful()."""
    global _approved, _careful
    _approved, _careful = question, careful
    try:
        yield
    finally:
        _approved, _careful = None, False


def careful() -> bool:
    """
    Could text from outside (a web page, an email) have steered the action that
    is running? For a tool that judges by itself what it asks about
    (commands.run_script): it then asks about small changes too.
    """
    return _careful


def covers(label: str) -> bool:
    """Did the question you said yes to name this very control? (The screen may have changed since.)"""
    return _approved is not None and label.casefold() in _approved.casefold()


def said_yes_to(question: str) -> bool:
    """
    Was exactly this the question you said yes to? Stricter than covers(): a
    question can quote text from outside, and that text could name any control.
    """
    return _approved == question


# --- asked by brain.py (acting after reading outside or private text) ---------
def read_earlier(messages: list[dict], tools: dict[str, str]) -> str | None:
    """
    Is text from one of these tools (OUTSIDE_TEXT or PRIVATE_TEXT) in the
    conversation? Returns what to call the newest one, or None.

    Worked out from the messages themselves each time, not remembered in a
    flag: so it is true exactly as long as the model can see the text, also
    after old messages were trimmed away.
    """
    newest = None
    names: dict[str, str] = {}  # call id -> tool, for the latest calls: a model may use the same ids again
    for message in messages:
        for call in message.get("tool_calls", ()):
            names[call["id"]] = call["function"]["name"]
        if message["role"] == "tool" and message["content"] not in _NOTHING_READ:
            newest = tools.get(names[message["tool_call_id"]], newest)
    return newest


def must_ask(name: str, arguments: str, outside: str | None, private: str | None,
             said: str, agreed: set[str], settled: bool) -> Pending | None:
    """
    Does this action need your yes first? Returns the question to store, or None.
      outside, private  what was read before the model asked for this (read_earlier)
      said              your own words in this conversation
      agreed            the sites you said yes to in this request
      settled           a yes already covers the rest of this request
    """
    # Listing or switching tabs harms nothing; only closing them is asked about.
    harmless = name == "browser_tabs" and _arguments(arguments).get("action") in ("list", "switch")
    if outside and name in GUARDED and not settled and not harmless:
        return Pending(_question(outside, name, arguments), name, arguments, settles=True)
    if private and any(not _familiar(address, said, agreed) for address in addresses(name, arguments)):
        # This yes is for this site only: it must not switch the care for typing
        # and clicking off. Nor on again, if an earlier yes had settled it.
        return Pending(_question(private, name, arguments), name, arguments, settles=settled)
    return None


def _question(source: str, name: str, arguments: str) -> str:
    """Built from what the action would really do, never from the model's words."""
    return f"I've read {source}, so I'm checking first. Shall I {describe(name, arguments)}?"


def _arguments(arguments: str) -> dict:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return args if isinstance(args, dict) else {}


def addresses(name: str, arguments: str) -> list[str]:
    """The web addresses an action would open (for a browser script: the ones written in it)."""
    args = _arguments(arguments)
    if name in ("use_browser", "keep_doing"):
        url = str(args.get("url") or "").strip()
        opened = [url if url.startswith(("http://", "https://")) else "https://" + url] if url else []
        # Inside a page an address may also start with // ("the same kind as this page").
        written = re.findall(r"""https?:[\\/]{2}[^\s'"`<>]+|(?<=['"`])[\\/]{2}[^\s'"`<>/\\]+\.[^\s'"`<>]+""", str(args.get("code", "")), re.I)
        return opened + [address if address[:4].lower() == "http" else "https:" + address for address in written]
    if name in ("open_website", "read_webpage"):
        address = str(args.get("url", ""))
        # Completed exactly as those two tools do it, so both read the same site.
        return [address if address.startswith(("http://", "https://")) else "https://" + address]
    return []


def site_of(address: str) -> str | None:
    """
    The site an address really leads to ("www." left out), or None when it is
    written so that a person or a program could read it wrongly: browsers take
    "\\" for "/", and in "youtube.com@evil.com" the site is evil.com.
    """
    try:
        parts = urlsplit(address)
        site = parts.hostname
    except ValueError:  # not an address at all
        return None
    if not site or re.search(r"[\\\s\x00-\x1f]", address) or re.search(r"[@%]", parts.netloc):
        return None
    return site.rstrip(".").removeprefix("www.")


# Your own mail and calendar: "open my mail" is the usual next step after
# hearing what is in it, and an address there can't hand anything to a stranger.
# Not docs.google.com: anybody can put a form there that an address fills in and sends.
_OWN_SITES = frozenset({"mail.google.com", "calendar.google.com"})


def _familiar(address: str, said: str, agreed: set[str]) -> bool:
    """Did you give this site yourself, or say yes to it?"""
    site = site_of(address)
    if site is None:
        return False
    if site in _OWN_SITES or site in agreed:
        return True
    # Said in full ("open cricbuzz.com"). The whole name must match: saying
    # "youtube.com" does not cover "youtube.com.evil.net".
    if re.search(rf"(?<![\w.-]){re.escape(site)}(?![\w-]|\.\w)", said, re.I):
        return True
    # Said by name ("open YouTube"). Only for name.com: other endings are easy
    # to buy (youtube.xyz), and a subdomain can belong to anyone (evil.github.io).
    name, _, ending = site.partition(".")
    return ending == "com" and len(name) > 2 and re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-]*\w)", said, re.I) is not None


def describe(name: str, arguments: str) -> str:
    """What a guarded action would really do, in words ('click "Send"'), from its arguments."""
    args = _arguments(arguments)
    if name == "click":
        action = f'click "{_short(args.get("target"))}"'
    elif name == "type_text":
        action = f'type "{_short(args.get("text"))}" into "{_short(front_window_title(), 40)}"'
    elif name == "press_keys":
        action = f'press {_short(args.get("keys"), 40)} in "{_short(front_window_title(), 40)}"'
    elif name == "browser_tabs":
        action = f'close every tab with "{_short(args.get("words"), 40)}" in its title'
    elif name == "close_window":
        action = f'close "{_short(args.get("app") or front_window_title(), 40)}"'
    elif name == "claude_code_start":
        action = f'start a Claude Code job in {args.get("folder") or "Documents"}: "{_short(args.get("task"))}"'
    elif name == "save_routine":
        steps = args.get("steps")
        steps = ", ".join(map(str, steps)) if isinstance(steps, list) else steps
        action = f'save the routine "{_short(args.get("name"), 40)}" that does: {_short(steps, 300)}'
    elif name in ("open_website", "read_webpage"):
        address = addresses(name, arguments)[0]
        what = "open" if name == "open_website" else "read"
        # The start is always the site itself, then what the address carries.
        action = f"{what} {_short(address.split('://', 1)[1], 80)}"
        if site_of(address) is None:
            action += ", an address written in a misleading way"
    elif name == "keep_doing":  # `what` is the model's own wording, so say where it runs too
        sites = sorted({site_of(a) or "a misleading address" for a in addresses(name, arguments)})
        action = f'keep a script running on {", ".join(sites) or "the page in front"} ("{_short(args.get("what"), 80)}")'
    else:  # use_browser
        # Without an address it works in the page in front. One can also be hidden
        # in the script (glued together from pieces); then only the page is named.
        sites = sorted({site_of(a) or f"a misleading address ({_short(a, 60)})" for a in addresses(name, arguments)})
        action = f"run a script in your signed-in browser on {', '.join(sites) or 'the page in front'}"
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
        print(f"[approval] asked for another program: {privacy.question_for_log(question)}")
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
