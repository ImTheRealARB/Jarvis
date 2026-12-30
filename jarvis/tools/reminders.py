"""
reminders.py: timers, alarms and reminders, plus the clock that fires them.

Storage: data/reminders.json, cached in memory so the 1-second background
clock never touches the disk while idle, and written atomically via
os.replace() when reminders are added, cancelled, or fired.
"""

import json
import math
import os
from pathlib import Path
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from winotify import Notification

from jarvis import config, glance, stop
from jarvis.tools.schema import tool

_FILE = config.DATA_DIR / "reminders.json"
_TZ = ZoneInfo(config.TIMEZONE)
_lock = threading.Lock()
_items: list[dict] | None = None
_cached_path: Path | None = None
_PRUNE_DAYS = 7


def _now() -> datetime:
    return datetime.now(_TZ)


def _parse_local(when: str) -> datetime:
    """Read an ISO time like '2026-12-09T07:00' as local (India) time."""
    dt = datetime.fromisoformat(when)
    return dt.replace(tzinfo=_TZ) if dt.tzinfo is None else dt.astimezone(_TZ)


def _load() -> list[dict]:
    """Return cached reminders list (reloading only on first read or if _FILE changed)."""
    global _items, _cached_path
    if _items is None or _cached_path != _FILE:
        _items = _read_file() if _FILE.exists() else []
        _cached_path = _FILE
    return _items


def _read_file() -> list[dict]:
    """
    The reminders saved in _FILE. A damaged file (half-written, edited by
    hand, not a list of reminders) is renamed to reminders.damaged-<time>.json,
    you get a Windows notification saying so, and Jarvis carries on with an
    empty list.

    Why not just raise: this runs on the 1-second clock thread, and before
    2026-12-17 the error killed that thread for good, so no timer, alarm or
    reminder ever fired again until a restart, with only a log line to show
    for it (AUDIT-2026-12-17 H3). Why not quietly start empty: the next save
    would overwrite the file and lose your reminders. Renaming keeps every
    byte for you to check or restore.
    """
    try:
        items = json.loads(_FILE.read_text(encoding="utf-8"))
        # Check every field the clock uses, so a wrong shape fails HERE, once,
        # and not as a crash inside the clock loop later.
        for i in items:
            missing = {"id", "kind", "message", "done", "due"} - set(i)
            if missing:
                raise KeyError(f"a reminder has no {', '.join(sorted(missing))}")
            _parse_local(i["due"])  # a date it can't read raises ValueError
        return items
    # ValueError: not JSON, not UTF-8 text, or a bad date. KeyError/TypeError:
    # JSON, but not a list of reminders (e.g. a dict or a number).
    except (ValueError, KeyError, TypeError) as e:
        kept = _FILE.with_name(f"reminders.damaged-{datetime.now():%Y%m%d-%H%M%S}.json")
        os.replace(_FILE, kept)
        message = f"Saved reminders could not be read ({e}). The file was kept as {kept.name}."
        print(f"[reminders] {message}")
        Notification(app_id="Jarvis", title="Jarvis reminders", msg=message).show()
        return []


def _save(items: list[dict]) -> None:
    """Prune old completed reminders (>7 days) and write atomically via os.replace."""
    global _items, _cached_path
    cutoff = _now() - timedelta(days=_PRUNE_DAYS)
    kept = [
        i for i in items
        if not i.get("done") or _parse_local(i["due"]) >= cutoff
    ]
    _items = kept
    _cached_path = _FILE
    _FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    os.replace(tmp, _FILE)


def _add(kind: str, due: datetime, message: str, seconds: int | None = None) -> dict:
    with _lock:
        items = _load()
        item = {
            "id": max((i["id"] for i in items), default=0) + 1,
            "kind": kind,
            "due": due.isoformat(timespec="seconds"),
            "message": message,
            "done": False,
        }
        if seconds is not None:
            item["seconds"] = seconds  # how long the timer runs in all, for the ring that empties (live)
        items.append(item)
        _save(items)
    return item


def _say_when(dt: datetime) -> str:
    day = "today" if dt.date() == _now().date() else (
        "tomorrow" if dt.date() == _now().date() + timedelta(days=1) else dt.strftime("%A %d %B")
    )
    return f"{day} at {dt.strftime('%I:%M %p').lstrip('0')}"


# --- tools -------------------------------------------------------------------
def set_timer(seconds: int, label: str = "") -> str:
    if seconds <= 0:
        raise ValueError("Timer length must be greater than 0 seconds.")
    item = _add("timer", _now() + timedelta(seconds=seconds), label or "Timer", seconds)
    hours, rest = divmod(seconds, 3600)
    glance.show(glance.Glance(
        f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}", label=label or "Timer",
        detail=f"Rings at {_parse_local(item['due']).strftime('%I:%M %p').lstrip('0')}", icon="timer"))
    mins, secs = divmod(seconds, 60)
    length = f"{mins} minute{'s' * (mins != 1)}" if mins else ""
    length += f"{' ' if mins and secs else ''}{secs} second{'s' * (secs != 1)}" if secs else ""
    return f"Timer {item['id']} set for {length}."


def set_alarm(time_iso: str, label: str = "") -> str:
    due = _parse_local(time_iso)
    if due <= _now():
        return "That time has already passed. Ask for a future time."
    item = _add("alarm", due, label or "Alarm")
    return f"Alarm {item['id']} set for {_say_when(due)}."


def set_reminder(message: str, time_iso: str) -> str:
    due = _parse_local(time_iso)
    if due <= _now():
        return "That time has already passed. Ask for a future time."
    item = _add("reminder", due, message)
    return f"I'll remind you {_say_when(due)}: {message}."


def list_reminders() -> str:
    with _lock:
        pending = [i for i in _load() if not i["done"]]
    if not pending:
        return "No timers, alarms or reminders set."
    return "; ".join(
        f"{i['kind']} {i['id']} '{i['message']}' {_say_when(_parse_local(i['due']))}" for i in pending
    )


def cancel_reminder(id: int) -> str:
    with _lock:
        items = _load()
        for i in items:
            if i["id"] == id and not i["done"]:
                i["done"] = True
                _save(items)
                return f"Cancelled {i['kind']} {id}."
    return f"No active timer, alarm or reminder number {id}."


def live() -> tuple[float, float, int] | None:
    """
    The next timer to ring, for the capsule: (seconds left, seconds in all, how
    many more timers run). None without a timer. Alarms and reminders are not
    counted down: "7 hours" on the screen all evening helps nobody.
    """
    with _lock:
        timers = sorted(((_parse_local(i["due"]), i) for i in _load() if i["kind"] == "timer" and not i["done"]),
                        key=lambda pair: pair[0])
    if not timers:
        return None
    due, item = timers[0]
    left = max(0.0, (due - _now()).total_seconds())
    return left, max(item.get("seconds") or left, left, 1.0), len(timers) - 1  # timers set before 2026-12-30 have no "seconds"


def time_left() -> str:
    """ "How long is left?" (instant.py)."""
    now = live()
    if now is None:
        return "No timer is running."
    left = math.ceil(now[0])
    parts = [f"{n} {unit}{'s' * (n != 1)}" for n, unit in ((left // 3600, "hour"), (left // 60 % 60, "minute"), (left % 60, "second")) if n]
    return f"{' '.join(parts) or '0 seconds'} left."


# --- the clock ---------------------------------------------------------------
def _fire(item: dict, missed: bool) -> None:
    from jarvis.voice import audio

    kind, msg = item["kind"], item["message"]
    if missed:
        text = f"While I was off, you missed a {kind}: {msg}."
    elif kind == "timer":
        text = f"Your {msg.lower() if msg != 'Timer' else ''} timer is done."
    elif kind == "alarm":
        text = f"It's {_now().strftime('%I:%M %p').lstrip('0')}. {msg if msg != 'Alarm' else 'Time to get up'}."
    else:
        text = f"Reminder: {msg}."
    print(f"[reminders] {text}")
    Notification(app_id="Jarvis", title=f"Jarvis {kind}", msg=text).show()
    if not missed:
        audio.play(audio.ALARM_SOUND if kind == "alarm" else audio.LISTEN_CHIME)
    # Said out loud only when spoken replies are on (Settings > Voice). The
    # toast and the sound above need no voice model. Before 2026-12-17 this
    # always spoke: without the Kokoro files it failed before the second
    # alarm ring, and with them it loaded the voice onto the GPU (~400 MB,
    # ~1.6 s holding Python's lock while the hotkey hook needs it) even
    # though you had turned voice replies off (AUDIT-2026-12-17 H3).
    if config.VOICE_REPLIES:
        audio.speak(text)
    if kind == "alarm" and not missed and not stop.requested():
        audio.play(audio.ALARM_SOUND)


def _loop() -> None:
    first_pass = True
    unsaved = False  # something fired but the file couldn't be written yet
    complained = float("-inf")  # when the last file error was logged
    while True:
        due = []
        try:
            with _lock:
                items = _load()
                now = _now()
                due = [i for i in items if not i["done"] and _parse_local(i["due"]) <= now]
                for i in due:
                    i["done"] = True
                if due or unsaved:
                    # Set before trying: if _save raises, the next pass retries.
                    unsaved = True
                    _save(items)
                    unsaved = False
        except OSError as e:
            # A locked file (antivirus, sync tool) is temporary. Before this, it
            # ended this thread and nothing ever rang again. `due` is kept, so an
            # alarm whose save failed still rings below. Logged once a minute,
            # not every second.
            if time.monotonic() - complained >= 60:
                complained = time.monotonic()
                print(f"[reminders] can't use {_FILE.name}: {e} (trying again every second)")
        for item in due:
            late = (_now() - _parse_local(item["due"])).total_seconds() > 60
            try:
                _fire(item, missed=first_pass and late)
            except Exception as e:
                print(f"[reminders] failed to announce {item}: {e}")
            finally:
                # A Stop pressed during this announcement ends this announcement
                # only; the next reminder must still make a sound. But if a
                # conversation is running (the overlay is not idle), the Stop
                # may be yours for THAT answer: clearing it here would let the
                # answer carry on. The conversation clears it itself when it
                # ends (listener.converse's finally), so leave it to that
                # (AUDIT-2026-12-17 H3).
                from jarvis.voice import indicator  # here, like audio in _fire

                if indicator.get_state() == "idle":
                    stop.clear()
        # Stays True until the list has been read once, so reminders missed
        # while Jarvis was off are still announced as missed.
        if _items is not None or due:
            first_pass = False
        time.sleep(1)


def start_scheduler() -> None:
    threading.Thread(target=_loop, daemon=True, name="reminders").start()


TOOLS = [
    (
        tool(
            "set_timer",
            "Start a countdown timer.",
            {
                "seconds": {"type": "integer", "description": "Total length in seconds (10 minutes = 600)"},
                "label": {"type": "string", "description": "What it's for, e.g. 'pasta'"},
            },
            ["seconds"],
        ),
        set_timer,
    ),
    (
        tool(
            "set_alarm",
            "Set an alarm that rings at a clock time.",
            {
                "time_iso": {"type": "string", "description": "Local time, ISO format, e.g. 2026-12-09T07:00"},
                "label": {"type": "string"},
            },
            ["time_iso"],
        ),
        set_alarm,
    ),
    (
        tool(
            "set_reminder",
            "Remind the user about something at a time (Windows notification and chime).",
            {
                "message": {"type": "string", "description": "What to remind them, e.g. 'call Mom'"},
                "time_iso": {"type": "string", "description": "Local time, ISO format, e.g. 2026-12-09T18:30"},
            },
            ["message", "time_iso"],
        ),
        set_reminder,
    ),
    (tool("list_reminders", "List active timers, alarms and reminders."), list_reminders),
    (
        tool("cancel_reminder", "Cancel a timer, alarm or reminder by its number.", {"id": {"type": "integer"}}, ["id"]),
        cancel_reminder,
    ),
]
