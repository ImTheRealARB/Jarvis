"""
pages.py: what the Jarvis window's Home, History, Routines and Shortcuts pages
show, and what their buttons do.

Every function returns plain lists, dicts and strings (JSON-able), because
pywebview hands the return value to the page's JavaScript. They live here and
not in __main__.py so tests can call them without opening a window.

One rule throughout: a missing file is a normal, empty state, but a damaged
file is SAID, in an "error" field the page shows. It is never treated as empty,
which would look like your data had vanished.

Must not import jarvis.config (see __main__.py).
"""

import json
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from jarvis import history as history_store
from jarvis import learn, remote, routines, running, timing, words

DATA = Path(__file__).resolve().parents[2] / "data"
REMINDERS = DATA / "reminders.json"
PAGE_FILE = DATA / "window.page"  # how a second launch asks the open window to change page
TIMING = timing.LOG_FILE
PAGES = ("home", "history", "routines", "shortcuts", "settings")

# pywebview runs each call from the page on its own thread. routine_check below
# borrows routines' save function for a moment, so the two must take turns.
_routine_lock = threading.Lock()


# --- which page to open ----------------------------------------------------------
def request_page(page: str) -> None:
    """Ask the window that is already open to show `page` (it looks every second or so)."""
    if page not in PAGES:
        raise ValueError(f"No such page: {page}")
    PAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PAGE_FILE.write_text(page, encoding="utf-8")


def take_page_request() -> str:
    """The page someone asked for ("" = nobody). Reading it removes it, so it happens once."""
    try:
        page = PAGE_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    PAGE_FILE.unlink(missing_ok=True)
    return page if page in PAGES else ""


# --- home ------------------------------------------------------------------------
def _upcoming() -> tuple[list[dict], str]:
    """Timers, alarms and reminders that haven't gone off yet, soonest first."""
    # tools/reminders.py owns this file. We only read it: it keeps the list in
    # memory while Jarvis runs, so a change written here would be overwritten.
    try:
        items = json.loads(REMINDERS.read_text(encoding="utf-8"))
        waiting = [
            {"id": i["id"], "kind": i["kind"], "message": i["message"], "due": i["due"],
             # seconds since 1970, so the page needs no time zone arithmetic
             "at": datetime.fromisoformat(i["due"]).timestamp()}
            for i in items if not i["done"]
        ]
    except FileNotFoundError:
        return [], ""
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [], f"{REMINDERS.name} can't be read ({e})."
    return sorted(waiting, key=lambda i: i["at"]), ""


def _week(today: date) -> tuple[dict | None, str]:
    """
    The last seven days, from runs/timing.jsonl (one line per request Jarvis
    answered). None when there were no requests: the page then shows how to
    start, never a row of zeroes.
    """
    days = [(today - timedelta(days=n)).isoformat() for n in range(6, -1, -1)]
    counts = dict.fromkeys(days, 0)
    local, times, damaged = 0, [], 0
    try:
        lines = TIMING.read_text(encoding="utf-8").splitlines() if TIMING.exists() else []
    except (OSError, ValueError) as e:
        return None, f"{TIMING.name} can't be read ({e})."
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            day, path, rounds, ms = row["at"][:10], row["path"], row["rounds"], row["ms"]
        except (ValueError, KeyError, TypeError):
            damaged += 1
            continue
        if day not in counts:
            continue
        counts[day] += 1
        # "Without the model": answered by a rule AND no model call happened
        # (an instant phrase that failed and fell back has rounds above 0).
        local += path != "model" and rounds == 0
        # "Time to answer": until the first sound or the first words showed.
        first = [ms[k] for k in ("first_audio", "first_text") if k in ms]
        answered = min(first) if first else ms.get("done")
        if answered is not None and not row.get("error"):
            times.append(answered)
    error = f"{damaged} unreadable line(s) in {TIMING.name} were left out." if damaged else ""
    total = sum(counts.values())
    if not total:
        return None, error
    return {
        "total": total,
        "local_share": local / total,
        "median_ms": timing.percentile(times, 50) if times else None,
        "days": [{"date": d, "count": counts[d]} for d in days],
    }, error


def home(today: date | None = None) -> dict:
    upcoming, upcoming_error = _upcoming()
    week, week_error = _week(today or date.today())
    recent = history("", "", 3)
    return {
        "upcoming": upcoming, "upcoming_error": upcoming_error,
        "week": week, "week_error": week_error,
        "recent": recent["items"], "recent_error": recent["error"],
    }


# --- history ---------------------------------------------------------------------
def history(query: str = "", before_id: str = "", limit: int = 100) -> dict:
    """
    Newest first. before_id: the last row the page already has, to get the ones
    older than it. "gone": True means that row no longer exists (history was
    cleared or trimmed), so the page should start again from the top.
    """
    try:
        found = history_store.recent(limit=history_store.MAX_LINES * 2, query=query or "")
    except (OSError, ValueError) as e:  # locked, or bytes that aren't text
        return {"items": [], "more": False, "gone": False, "error": f"History can't be read ({e})."}
    start = 0
    if before_id:
        start = next((n + 1 for n, e in enumerate(found) if e.get("id") == before_id), None)
        if start is None:
            return {"items": [], "more": False, "gone": True, "error": ""}
    return {"items": found[start:start + limit], "more": len(found) > start + limit, "gone": False, "error": ""}


def delete_history(entry_id: str) -> None:
    history_store.remove(entry_id)


def clear_history() -> None:
    history_store.clear()


# --- routines --------------------------------------------------------------------
def _routine(r: routines.Routine) -> dict:
    return {"id": r.id, "name": r.name, "steps": list(r.steps), "phrases": list(r.phrases)}


def routines_list() -> dict:
    try:
        return {"items": [_routine(r) for r in routines.load()], "error": "", "max_steps": routines.MAX_STEPS}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"items": [], "error": f"{routines.FILE.name} can't be read ({e}). Fix or delete it.",
                "max_steps": routines.MAX_STEPS}


def routine_save(name: str, steps: list[str], phrases: list[str] | None = None, id: str | None = None) -> dict:
    """{"ok": True, "id": ...} or {"ok": False, "error": a sentence for the person}."""
    damaged = routines_list()["error"]
    if damaged:  # saving would fail with a JSON parser's message: say it plainly instead
        return {"ok": False, "error": damaged}
    with _routine_lock:
        try:
            saved = routines.save(name, steps, phrases, id or None)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
    return {"ok": True, "id": saved.id, "error": ""}


def routine_check(name: str, steps: list[str], phrases: list[str] | None = None, id: str | None = None) -> str:
    """
    What would be wrong with saving this ("" = nothing), for messages while you
    type. It runs the real save with its final write switched off, so the rules
    can never drift from routines.py's.
    """
    if damaged := routines_list()["error"]:
        return damaged
    with _routine_lock:
        write = routines._store
        routines._store = lambda _: None
        try:
            routines.save(name, steps, phrases, id or None)
        except ValueError as e:
            return str(e)
        finally:
            routines._store = write
    return ""


def routine_remove(id: str) -> None:
    routines.remove(id)


# --- asking the running Jarvis ---------------------------------------------------
def run(text: str) -> None:
    """Hand a request to the running Jarvis. Raises RuntimeError (worded for people) if it isn't running."""
    remote.send(text)


def cancel_reminder(id: int) -> None:
    # Sent as a request, not written to the file: see _upcoming.
    remote.send(f"cancel reminder {int(id)}")


# --- shortcuts -------------------------------------------------------------------
# The phrases instant.py answers with no model call, grouped for reading. Kept
# as data here; tests/test_window_pages.py feeds every one to instant.match(),
# so a phrase that stops working fails a test instead of lying on screen.
# Each row: (what you can say, what it does).
BUILTIN: list[tuple[str, list[tuple[list[str], str]]]] = [
    ("Sound", [
        (["volume up", "louder", "turn it up"], "Volume up 10"),
        (["volume down", "quieter", "turn it down"], "Volume down 10"),
        (["set volume to 30"], "Volume to any level"),
        (["mute"], "Mute"),
        (["unmute"], "Unmute"),
    ]),
    ("Screen", [
        (["brightness up", "brighter"], "Brightness up 10"),
        (["brightness down", "dimmer"], "Brightness down 10"),
        (["set brightness to 60"], "Brightness to any level"),
        (["lock the screen", "lock"], "Lock the laptop"),
    ]),
    ("Music and video", [
        (["pause", "play", "resume"], "Play or pause"),
        (["next song", "skip"], "Next track"),
        (["previous song", "go back a song"], "Previous track"),
        (["play lo-fi beats on YouTube"], "Play it on YouTube"),
    ]),
    ("Browser", [
        (["next tab"], "Next tab"),
        (["previous tab"], "Previous tab"),
        (["new tab"], "New tab"),
        (["zoom in"], "Zoom in"),
        (["zoom out"], "Zoom out"),
        (["refresh", "reload"], "Reload the page"),
        (["scroll down", "page down"], "Scroll down"),
        (["scroll up", "page up"], "Scroll up"),
        (["scroll down a little"], "Scroll down a bit"),
        (["stop scrolling"], "Stop the scrolling Jarvis started"),
    ]),
    ("Apps and sites", [
        (["open notepad"], "Open any app by name"),
        (["go to YouTube", "go to Instagram", "go to Reddit"], "Open the site"),
        (["open reels"], "Instagram Reels"),
        (["open twitter and scroll"], "Open a feed and scroll it"),
    ]),
    ("Windows", [
        (["left half", "right half"], "Snap the window you are in"),
        (["maximise", "minimise"], "Maximise or minimise it"),
        (["move this to the other screen"], "Send it to the other screen"),
        (["put it back"], "Undo the last move"),
        (["show desktop"], "Minimise everything"),
        (["bring my windows back"], "Undo that"),
    ]),
    ("Sums and lookups", [
        (["18% of 4500", "12.5 * 8"], "Work it out"),
        (["5 miles in km", "100 usd in inr"], "Convert it"),
        (["what's the time in Tokyo"], "The time somewhere else"),
        (["weather", "weather tomorrow"], "The forecast"),
        (["nifty", "sensex", "gold price"], "The market"),
    ]),
    ("Timers and questions", [
        (["set a timer for 5 minutes"], "Start a timer"),
        (["how long is left"], "Time left on it"),
        (["what time is it"], "Say the time"),
        (["what's the date", "what day is it"], "Say the date"),
        (["battery", "how much battery is left"], "Say the battery level"),
    ]),
    ("Follow-ups", [
        (["again", "once more"], "Repeat the last small change"),
        (["a little more", "a bit more"], "The same, by a smaller step"),
    ]),
    ("Learning", [
        (["what have you learned"], "List what it learned"),
        (["forget that shortcut"], "Switch off the one that just ran"),
    ]),
]

_MEDIA = {"play_pause": "Plays or pauses", "next": "Skips to the next track", "previous": "Goes back a track"}


def _action_words(tool: str, arguments: dict) -> str:
    """A learned rule's action as a sentence."""
    if tool == "open_website":
        address = str(arguments.get("url", "")).split("://")[-1].removeprefix("www.").rstrip("/")
        return f"Opens {address}" + (" and scrolls" if arguments.get("keep_scrolling") else "")
    if tool == "open_app":
        return f"Opens {arguments.get('name', 'an app')}"
    if tool == "play_youtube":
        return f"Plays {arguments.get('query', 'a video')} on YouTube"
    if tool == "stop_autoscroll":
        return "Stops scrolling"
    if tool in ("set_volume", "set_brightness"):
        what = "volume" if tool == "set_volume" else "brightness"
        if arguments.get("mute") is not None:
            return "Mutes the sound" if arguments["mute"] else "Unmutes the sound"
        if arguments.get("level") is not None:
            return f"Sets {what} to {arguments['level']}"
        change = arguments.get("change") or 0
        return f"Turns {what} {'up' if change > 0 else 'down'}"
    if tool == "media":
        return _MEDIA.get(arguments.get("action"), "Presses a media key")
    if tool == "lock_screen":
        return "Locks the laptop"
    return tool.replace("_", " ").capitalize()


def _fresh_rules() -> list:
    """learn.py's rules, read from the file again (it normally reads once and remembers)."""
    learn._memory, learn._broken = None, ""
    return learn._load().rules


def shortcuts() -> dict:
    learned, error = [], ""
    try:
        for n, rule in enumerate(_fresh_rules()):
            learned.append({
                "n": n, "example": rule.example, "action": _action_words(rule.tool, rule.arguments),
                "state": "off" if rule.off else "on" if rule.live else "trial",
                "agreed": rule.agreed, "needed": learn.AGREEMENTS_NEEDED, "used": rule.used, "why": rule.off,
            })
        error = learn._broken
    except (AttributeError, TypeError) as e:  # JSON of the wrong shape inside a rule
        error = f"{learn.FILE.name} can't be read ({e})."
    taught, words_error = [], ""
    try:
        taught = words.load()
    except (OSError, RuntimeError) as e:
        words_error = str(e)
    return {
        "learned": learned, "error": error, "words": taught, "words_error": words_error,
        # The running Jarvis holds its own copy and writes the whole file back,
        # which would undo any change made here. So: switches only while it is off.
        "editable": running.status() == "off",
        "builtin": [{"topic": topic, "rows": [{"say": say, "does": does} for say, does in rows]}
                    for topic, rows in BUILTIN],
    }


def set_shortcut(n: int, example: str, on: bool) -> None:
    """Switch a learned rule on or off. Only while Jarvis isn't running (see shortcuts)."""
    if running.status() != "off":
        raise RuntimeError("Jarvis is running and would undo this. Say \"forget that shortcut\" after it runs.")
    rules = _fresh_rules()
    if learn._broken:
        raise RuntimeError(learn._broken)
    if not 0 <= n < len(rules) or rules[n].example != example:
        raise RuntimeError("The list changed. Try again.")
    rule = rules[n]
    if not on:
        learn.turn_off(rule, "switched off by hand")
        return
    # Undoing your own switch-off keeps its progress. One that was switched off
    # because it got something wrong has to prove itself again.
    if rule.off != "switched off by hand":
        rule.agreed = 0
    rule.off = ""
    learn._save()
