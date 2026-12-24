"""
alfred.py: ask Alfred, the owner's app for notes, tasks, calendar, mail and the job hunt on this laptop.

Alfred keeps the data and shows the screens; Jarvis is the voice. They talk
over MCP (Model Context Protocol: a standard way for one program to offer
"tools" to another). Underneath, it is one small HTTP request on this laptop,
so we send it ourselves instead of loading the `mcp` library, which is slow to
import and would delay every start (see AUDIT-2026-12-17 M5).

Two locks guard it:
- Alfred only listens on 127.0.0.1, so no other machine can reach it.
- Every request must carry a token. Alfred makes it when the user turns on
  "Let Jarvis in" and keeps it in Windows Credential Manager. We read it there,
  so it is never in .env. No token means these tools are not loaded at all.

Jarvis can only read, and ask for a task to be added. Alfred puts each addition
on a card, and nothing changes until the user approves the card in Alfred.
"""

import ctypes
import json
from ctypes import wintypes

import urllib3

from jarvis import net
from jarvis.tools.schema import tool

_URL = "http://127.0.0.1:8767/mcp"
_TOKEN_NAME = "jarvis-token.Alfred"  # what Alfred calls it in Credential Manager
# A local program answers in milliseconds. If Alfred is closed, Windows needs up
# to 2 s to say so, which is too long to sit in silence for, so give up sooner.
_TIMEOUT = urllib3.Timeout(connect=0.5, read=10.0)


class _CREDENTIAL(ctypes.Structure):
    """Windows' own layout of a saved credential (CREDENTIALW in wincred.h)."""
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD), ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR), ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)), ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p), ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


# Our own handle, never the shared ctypes.windll one: argtypes set there would
# change it for every other module.
_advapi = ctypes.WinDLL("advapi32", use_last_error=True)
_advapi.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(_CREDENTIAL))]
_advapi.CredReadW.restype = wintypes.BOOL
_advapi.CredFree.argtypes = [ctypes.c_void_p]
_advapi.CredFree.restype = None
_CRED_TYPE_GENERIC = 1
_ERROR_NOT_FOUND = 1168


def token() -> str | None:
    """The token Alfred made for us, or None if the user has not let Jarvis in."""
    found = ctypes.POINTER(_CREDENTIAL)()
    if not _advapi.CredReadW(_TOKEN_NAME, _CRED_TYPE_GENERIC, 0, ctypes.byref(found)):
        code = ctypes.get_last_error()
        if code == _ERROR_NOT_FOUND:
            return None
        raise ctypes.WinError(code)
    try:
        c = found.contents
        return ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize).decode("utf-16-le")
    finally:
        _advapi.CredFree(found)  # Windows made this copy, so we must hand it back


def _ask(name: str, **args) -> str:
    """Run one of Alfred's tools and return its words."""
    key = token()  # read each time, so switching it off in Alfred counts at once
    if key is None:
        return "Alfred doesn't let me in any more. The switch is in Alfred's Settings: Let Jarvis in."
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": {k: v for k, v in args.items() if v}}}
    try:
        reply = net.pool.request(
            "POST", _URL, body=json.dumps(body), timeout=_TIMEOUT, retries=False, redirect=False,
            headers={"Content-Type": "application/json", "Accept": "application/json", "Authorization": f"Bearer {key}"})
    except urllib3.exceptions.HTTPError:
        return "Alfred isn't answering. He is probably closed: open the Alfred app and ask again."
    if reply.status != 200:
        return f"Alfred refused the request (error {reply.status}). Turn Let Jarvis in off and on again in Alfred's Settings."
    answer = reply.json()
    if "error" in answer:
        return f"Alfred couldn't do that: {answer['error'].get('message', 'no reason given')}"
    return "\n".join(part["text"] for part in answer["result"]["content"] if part.get("type") == "text")


def alfred_pending() -> str:
    return _ask("pending")


def alfred_calendar(from_day: str, to_day: str = "") -> str:
    return _ask("find_events", **{"from": from_day, "to": to_day or from_day})


def alfred_mail(query: str) -> str:
    return _ask("find_mail", query=query)


def alfred_notes(query: str = "", path: str = "") -> str:
    return _ask("read_note", path=path) if path else _ask("find_notes", query=query)


def alfred_add_task(title: str, due: str = "", details: str = "") -> str:
    return _ask("add_task", title=title, due=due, notes=details)


TOOLS = [
    (
        tool(
            "alfred_pending",
            "What the user has pending: every open task (late, today, later, undated), the calendar for the next "
            "7 days, the mail that needs an answer and where the job hunt stands, already counted. Instant. Use it for "
            "\"what have I got pending\", \"what's on today\", \"any mail that matters\", to-dos and briefings, and trust "
            "its counts.",
        ),
        alfred_pending,
    ),
    (
        tool(
            "alfred_calendar",
            "Calendar events on other days than the next 7. Instant.",
            {"from_day": {"type": "string", "description": "First day, like 2026-12-31"},
             "to_day": {"type": "string", "description": "Last day; empty = only the first"}},
            ["from_day"],
        ),
        alfred_calendar,
    ),
    (
        tool(
            "alfred_mail",
            "Search the mail of the last two weeks, also what Alfred set aside: sender, date and one line about each. "
            "Instant. For the full text of a letter use ask_my_accounts.",
            {"query": {"type": "string", "description": "One or two words: a name, a company or a subject"}},
            ["query"],
        ),
        alfred_mail,
    ),
    (
        tool(
            "alfred_notes",
            "The user's written notes in the Alfred app. Search first, then call again with a path to read that note.",
            {"query": {"type": "string", "description": "One or two words; empty = latest notes"},
             "path": {"type": "string", "description": "A path from the search, to read that note in full"}},
        ),
        alfred_notes,
    ),
    (
        tool(
            "alfred_add_task",
            "Put a new task (to-do) in front of the user. It waits on a card in Alfred until they approve it there, so "
            "say that it is waiting, never that it is added. For something at a time of day use set_reminder instead.",
            {"title": {"type": "string", "description": "Short, starting with a verb"},
             "due": {"type": "string", "description": "Date like 2026-12-31, only if they gave one"},
             "details": {"type": "string", "description": "Only if there are any"}},
            ["title"],
        ),
        alfred_add_task,
    ),
]
